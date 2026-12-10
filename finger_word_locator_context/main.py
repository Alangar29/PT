# -*- coding: utf-8 -*-
"""
main.py  --  API del servidor SALI (Cloud Run)

POST /process   recibe una imagen (multipart/form-data) y devuelve JSON con la
                traduccion, los ejemplos y el audio MP3 en base64.
GET  /health    comprobacion de vida.

Campos del formulario de POST /process:
    image      (archivo)  foto con texto y el dedo apuntando
    direccion  EN-ES | ES-EN              (por defecto EN-ES)
    nivel      Basico | Intermedio | Avanzado   (por defecto Intermedio)
    nueva      true | false   false = la palabra ya esta en el historial
                              (no se generan ejemplos)

Respuesta: siempre 200 con 'header.status' = 'success' o 'failed'. Si falla
por un motivo funcional (sin mano, sin texto, confianza baja, error del CORE
IA...) se incluye igualmente 'audio_base64' con el audio de error (RF15)
para que la app lo reenvie a los lentes. Los errores de uso (imagen vacia,
muy grande, parametros invalidos, token) usan codigos HTTP 4xx.
"""
import base64
import logging
import os

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile

import config
import core_ia
import pipeline

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("sali.api")

app = FastAPI(title="SALI - Servidor CORE IA")


@app.on_event("startup")
def check_model():
    if not os.path.exists(config.HAND_MODEL_PATH):
        raise RuntimeError(
            f"Falta el modelo de MediaPipe en {config.HAND_MODEL_PATH}")


def verify_auth(authorization: str | None = Header(default=None)):
    """Con REQUIRE_FIREBASE_AUTH=true exige 'Authorization: Bearer <ID token de
    Firebase>'. Por defecto esta desactivado (pruebas)."""
    if not config.REQUIRE_FIREBASE_AUTH:
        return None
    if not config.GCP_PROJECT:
        raise HTTPException(500, "Falta GOOGLE_CLOUD_PROJECT para validar el token.")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Falta el token de autenticación.")
    from google.auth.transport import requests as g_requests
    from google.oauth2 import id_token
    try:
        return id_token.verify_firebase_token(
            authorization.split(" ", 1)[1].strip(),
            g_requests.Request(), audience=config.GCP_PROJECT)
    except Exception:
        raise HTTPException(401, "Token inválido o vencido.")


def _b64(audio):
    return base64.b64encode(audio).decode("ascii") if audio else None


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/process")
def process(
    image: UploadFile = File(...),
    direccion: str = Form("EN-ES"),
    nivel: str = Form("Intermedio"),
    nueva: bool = Form(True),
    _user=Depends(verify_auth),
):
    direccion = direccion.strip().upper()
    if direccion not in core_ia.DIRECCIONES:
        raise HTTPException(400, "direccion debe ser EN-ES o ES-EN.")
    try:
        nivel = core_ia.normalizar_nivel(nivel)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    data = image.file.read(config.MAX_IMAGE_BYTES + 1)
    if not data:
        raise HTTPException(400, "La imagen está vacía.")
    if len(data) > config.MAX_IMAGE_BYTES:
        raise HTTPException(413, "La imagen excede el tamaño máximo.")

    try:
        result = pipeline.process_image(data, direccion, nivel, nueva)
    except pipeline.ProcessError as exc:
        log.warning("Fallo funcional: %s (%s)", exc.code, exc.detail)
        return {
            "header": {"status": "failed", "codigo": exc.code},
            "output": {"audio_error": "Error en traducción",
                       "detalle": exc.detail},
            "parametros": {"direccion": direccion, "nivel": nivel,
                           "nueva": nueva, "modelo": config.GEMINI_MODEL},
            "timings_ms": {k: round(v) for k, v in exc.timings.items()},
            "audio_base64": _b64(pipeline.error_audio(exc.code)),
            "audio_format": "mp3",
        }
    except Exception:
        log.exception("Error inesperado en /process")
        raise HTTPException(500, "Error interno del servidor.")

    audio = result.pop("audio")
    result["audio_base64"] = _b64(audio)
    result["audio_format"] = "mp3"
    return result
