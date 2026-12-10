# -*- coding: utf-8 -*-
"""Prueba el servidor desplegado: manda una foto y guarda el MP3 y el JSON.

    python probar_servidor.py https://TU-SERVICIO.run.app output/captura.jpg
    python probar_servidor.py URL foto.jpg --direccion ES-EN --nivel Basico
"""
import argparse
import base64
import json

import requests

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("imagen")
ap.add_argument("--direccion", default="EN-ES")
ap.add_argument("--nivel", default="Intermedio")
ap.add_argument("--sin-ejemplos", action="store_true")
ap.add_argument("--token", help="ID token de Firebase (si el servidor lo exige)")
args = ap.parse_args()

headers = {"Authorization": f"Bearer {args.token}"} if args.token else {}
with open(args.imagen, "rb") as f:
    r = requests.post(
        args.url.rstrip("/") + "/process",
        files={"image": ("foto.jpg", f, "image/jpeg")},
        data={"direccion": args.direccion, "nivel": args.nivel,
              "nueva": "false" if args.sin_ejemplos else "true"},
        headers=headers, timeout=120)

print("HTTP", r.status_code)
if r.status_code != 200:
    print(r.text)
    raise SystemExit(1)

body = r.json()
audio_b64 = body.pop("audio_base64", None)
if audio_b64:
    with open("respuesta.mp3", "wb") as f:
        f.write(base64.b64decode(audio_b64))
    print("Audio guardado en respuesta.mp3")
with open("respuesta.json", "w", encoding="utf-8") as f:
    json.dump(body, f, ensure_ascii=False, indent=2)
print(json.dumps(body["header"], ensure_ascii=False), body.get("timings_ms"))
print("JSON guardado en respuesta.json")
