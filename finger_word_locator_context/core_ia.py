# -*- coding: utf-8 -*-
"""
core_ia.py

CORE IA: una sola llamada a Gemini que (1) corrige errores del OCR, (2) usa la
ventana de contexto para elegir el sentido correcto, incluyendo expresiones de
varias palabras ("break up"), y (3) si la palabra es nueva, genera 2 ejemplos
adaptados al nivel MCER del usuario (secciones 5.1 y 5.2 del reporte).
"""
import json
import unicodedata

import config

SYSTEM_PROMPT = (
    "Actúas como un microservicio de traducción e inteligencia lingüística de "
    "baja latencia. No tienes permitido generar introducciones, saludos ni "
    "explicaciones fuera del JSON solicitado. Tu prioridad es ser conciso para "
    "facilitar la síntesis de voz (TTS)."
)

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "palabra_corregida": {"type": "string"},
        "expresion": {"type": "string"},
        "traduccion_audible": {"type": "string"},
        "ejemplo_visual_1": {"type": "string"},
        "traduccion_ejemplo_1": {"type": "string"},
        "ejemplo_visual_2": {"type": "string"},
        "traduccion_ejemplo_2": {"type": "string"},
    },
    "required": [
        "palabra_corregida", "expresion", "traduccion_audible",
        "ejemplo_visual_1", "traduccion_ejemplo_1",
        "ejemplo_visual_2", "traduccion_ejemplo_2",
    ],
}

DIRECCIONES = {
    "EN-ES": ("inglés", "español", "es"),
    "ES-EN": ("español", "inglés", "en"),
}


class CoreIAError(Exception):
    def __init__(self, code, detail=""):
        super().__init__(code)
        self.code = code
        self.detail = detail


def normalizar_nivel(nivel: str) -> str:
    """'basico', 'Básico', 'BASICO' -> 'Básico' (idem Intermedio/Avanzado)."""
    key = "".join(
        c for c in unicodedata.normalize("NFD", (nivel or "").strip().lower())
        if unicodedata.category(c) != "Mn"
    )
    for nombre in config.NIVEL_REGLAS:
        base = "".join(
            c for c in unicodedata.normalize("NFD", nombre.lower())
            if unicodedata.category(c) != "Mn"
        )
        if key == base:
            return nombre
    raise ValueError("nivel debe ser Básico, Intermedio o Avanzado")


def build_prompt(word, window_marked, direccion, nivel, nueva):
    origen, destino, _ = DIRECCIONES[direccion]
    reglas = [
        f"Dirección: {origen} → {destino}.",
        f"Palabra señalada (OCR, puede tener errores de lectura): \"{word}\"",
        f"Contexto (la palabra señalada va entre corchetes): \"{window_marked}\"",
        "",
        "Instrucciones:",
        "1. Corrige la palabra si el OCR la leyó mal (ej. \"H0use\" → \"House\") "
        "y devuélvela en palabra_corregida.",
        "2. Usa el contexto para elegir el sentido correcto. Si la palabra forma "
        "parte de una expresión de varias palabras (phrasal verb, modismo, "
        "locución) presente en el contexto, traduce la expresión completa, "
        "escríbela en 'expresion' y la traducción debe corresponder a ella. "
        "Si no hay expresión, deja 'expresion' vacío.",
        f"3. traduccion_audible: solo la traducción al {destino}, texto limpio, "
        "sin símbolos ni explicaciones, lo más breve posible.",
    ]
    if nueva:
        reglas += [
            f"4. Genera 2 oraciones de ejemplo en {origen} que usen la palabra "
            f"(o la expresión) con el mismo sentido del contexto, cada una con su "
            f"traducción al {destino}. Nivel del usuario: {nivel} "
            f"({config.NIVEL_REGLAS[nivel]}).",
        ]
    else:
        reglas += [
            "4. La palabra ya fue traducida antes: deja vacíos ejemplo_visual_1, "
            "traduccion_ejemplo_1, ejemplo_visual_2 y traduccion_ejemplo_2.",
        ]
    return "\n".join(reglas)


_client = None


def get_client():
    global _client
    if _client is None:
        from google import genai
        if config.GEMINI_API_KEY:
            _client = genai.Client(api_key=config.GEMINI_API_KEY)
        else:
            _client = genai.Client(
                vertexai=True,
                project=config.GCP_PROJECT or None,
                location=config.GCP_LOCATION,
            )
    return _client


def translate_with_context(word, window_marked, direccion, nivel, nueva, client=None):
    """Llama a Gemini y devuelve el dict del CORE IA ya validado."""
    from google.genai import types

    prompt = build_prompt(word, window_marked, direccion, nivel, nueva)
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=RESPONSE_SCHEMA,
        thinking_config=types.ThinkingConfig(
            thinking_level=config.GEMINI_THINKING_LEVEL
        ),
    )
    try:
        client = client or get_client()
        response = client.models.generate_content(
            model=config.GEMINI_MODEL, contents=prompt, config=cfg
        )
        data = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise CoreIAError("respuesta_invalida", str(exc))
    except Exception as exc:  # errores de red, cuota, permisos...
        raise CoreIAError("core_ia_error", f"{type(exc).__name__}: {exc}")

    if not str(data.get("traduccion_audible", "")).strip():
        raise CoreIAError("respuesta_invalida", "Gemini no devolvió traducción.")
    for key in RESPONSE_SCHEMA["required"]:
        data.setdefault(key, "")
    return data
