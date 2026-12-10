# -*- coding: utf-8 -*-
"""Configuracion del servidor (todo se puede cambiar con variables de entorno)."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- CORE IA (Gemini) ---
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_THINKING_LEVEL = os.getenv(
    "GEMINI_THINKING_LEVEL", "LOW")  # LOW | MEDIUM | HIGH
# Si GEMINI_API_KEY esta definida se usa la API de Gemini con llave; si no,
# se usa Vertex AI con las credenciales de la cuenta de servicio de Cloud Run.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GCP_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
GCP_LOCATION = os.getenv("GCP_LOCATION", "global")

# --- Vision / MediaPipe (regla del reporte: RNF02) ---
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.85"))
ENFORCE_MIN_CONFIDENCE = os.getenv(
    "ENFORCE_MIN_CONFIDENCE", "true").lower() == "true"
INDEX_FINGER_TIP = 8
HAND_MODEL_PATH = os.getenv(
    "HAND_MODEL_PATH", os.path.join(BASE_DIR, "hand_landmarker.task"))
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(8 * 1024 * 1024)))

# --- TTS (Cloud Text-to-Speech, voces Neural2) ---
TTS_VOICES = {
    "es": os.getenv("TTS_VOICE_ES", "es-US-Neural2-A"),
    "en": os.getenv("TTS_VOICE_EN", "en-US-Neural2-C"),
}
TTS_LANG_CODES = {"es": "es-US", "en": "en-US"}

# --- Autenticacion (Firebase Auth); desactivada por defecto para las pruebas ---
REQUIRE_FIREBASE_AUTH = os.getenv(
    "REQUIRE_FIREBASE_AUTH", "false").lower() == "true"

# Palabras maximas de los ejemplos por nivel (seccion 5.1.2 del reporte)
NIVEL_REGLAS = {
    "Básico": "vocabulario de alta frecuencia, presente simple, máximo 6 palabras por oración",
    "Intermedio": "vocabulario funcional, tiempos compuestos (pasado/futuro), de 7 a 12 palabras por oración",
    "Avanzado": "vocabulario técnico o académico, estructuras complejas, más de 12 palabras por oración",
}
