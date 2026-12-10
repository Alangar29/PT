# -*- coding: utf-8 -*-
"""
pipeline.py

Flujo del servidor (sin camara, sin ventanas, sin sys.exit):

    imagen -> OCR (Cloud Vision) + MediaPipe (punta del indice, en paralelo)
           -> palabra mas cercana -> ventana de contexto
           -> CORE IA (Gemini en Vertex AI) -> Cloud Text-to-Speech -> MP3

Reutiliza las funciones de finger_word_context.py y core_ia.py / tts.py.
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

import config
import core_ia
import tts
import finger_word_context as fwc
from context_window import (
    CONTEXT_WORDS_PER_SIDE,
    extract_context_window,
    window_text_marked,
)

log = logging.getLogger("sali.pipeline")

TZ_MX = timezone(timedelta(hours=-6))  # UTC-6

# Mensajes de audio para los errores de vision (RF15)
ERROR_PHRASES = {
    "sin_mano": "No detecté tu dedo. Intenta de nuevo.",
    "sin_texto": "No encontré texto en la imagen. Intenta de nuevo.",
    "confianza_baja": "No pude leer la palabra con claridad. Intenta de nuevo.",
    "imagen_invalida": "La imagen no es válida. Intenta de nuevo.",
}
DEFAULT_ERROR_PHRASE = "Ocurrió un error en la traducción. Intenta de nuevo."


class ProcessError(Exception):
    """Fallo funcional del pipeline (la app debe reproducir el audio de error)."""

    def __init__(self, code, detail="", timings=None):
        super().__init__(code)
        self.code = code
        self.detail = detail
        self.timings = timings or {}


@lru_cache(maxsize=8)
def error_audio(code):
    """MP3 con el mensaje de error (se sintetiza una vez y queda en cache).
    Devuelve None si la sintesis falla."""
    phrase = ERROR_PHRASES.get(code, DEFAULT_ERROR_PHRASE)
    try:
        return tts.synthesize(phrase, "es", client=fwc.get_tts_client())
    except Exception:
        log.exception("No se pudo sintetizar el audio de error '%s'", code)
        return None


def _detect_fingertip(image_bgr):
    """MediaPipe Hand Landmarker (igual que en finger_word_context.py)."""
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=config.HAND_MODEL_PATH),
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        running_mode=mp_vision.RunningMode.VIDEO,
    )
    with mp_vision.HandLandmarker.create_from_options(options) as detector:
        return fwc.get_index_fingertip(image_bgr, detector)


def _timed(fn, *args):
    s = time.perf_counter()
    value = fn(*args)
    return value, (time.perf_counter() - s) * 1000


def process_image(image_bytes, direccion, nivel, nueva):
    """Ejecuta todo el flujo. Devuelve un dict con la misma forma de
    resultado.json mas la clave 'audio' (bytes MP3).
    Lanza ProcessError si algo falla."""
    t_start = time.perf_counter()
    timings = {}

    # --- 1. Decodificar la imagen ---
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ProcessError("imagen_invalida", "No se pudo decodificar la imagen.")

    # --- 2. OCR y MediaPipe en paralelo ---
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_ocr = pool.submit(_timed, fwc.get_ocr_words, image)
            f_hand = pool.submit(_timed, _detect_fingertip, image)
            words, timings["ocr"] = f_ocr.result()
            fingertip, timings["mediapipe"] = f_hand.result()
    except Exception as exc:
        log.exception("Fallo en OCR o MediaPipe")
        raise ProcessError("vision_error", f"{type(exc).__name__}: {exc}")

    if fingertip is None:
        raise ProcessError("sin_mano", "No se detectó ninguna mano.", timings)
    nearest = fwc.find_nearest_word(fingertip, words)
    if nearest is None:
        raise ProcessError("sin_texto", "No se detectó texto.", timings)

    # --- 3. Palabra mas cercana y confianza minima (RNF02) ---
    i, distance = nearest
    chosen = words[i]
    if config.ENFORCE_MIN_CONFIDENCE and chosen["confidence"] < config.MIN_CONFIDENCE:
        raise ProcessError(
            "confianza_baja",
            f"Confianza {chosen['confidence']:.2f} < {config.MIN_CONFIDENCE}.",
            timings)

    # --- 4. Ventana de contexto ---
    window = extract_context_window(words, i, CONTEXT_WORDS_PER_SIDE)

    # --- 5. CORE IA (Gemini en Vertex AI) ---
    s = time.perf_counter()
    try:
        ia = core_ia.translate_with_context(
            chosen["text"], window_text_marked(window), direccion, nivel, nueva)
    except core_ia.CoreIAError as exc:
        timings["core_ia"] = (time.perf_counter() - s) * 1000
        raise ProcessError(exc.code, exc.detail, timings)
    timings["core_ia"] = (time.perf_counter() - s) * 1000

    # --- 6. Audio (Cloud Text-to-Speech) ---
    s = time.perf_counter()
    try:
        audio = tts.synthesize(
            ia["traduccion_audible"], core_ia.DIRECCIONES[direccion][2],
            client=fwc.get_tts_client())
    except tts.TTSError as exc:
        timings["tts"] = (time.perf_counter() - s) * 1000
        raise ProcessError(exc.code, exc.detail, timings)
    timings["tts"] = (time.perf_counter() - s) * 1000
    timings["total"] = (time.perf_counter() - t_start) * 1000

    return {
        "header": {"status": "success"},
        "output": {
            "palabra": ia["palabra_corregida"] or chosen["text"],
            "palabra_ocr": chosen["text"],
            "contexto": window["text"],
            "expresion": ia["expresion"],
            "traduccion_audible": ia["traduccion_audible"],
            "ejemplo_visual_1": ia["ejemplo_visual_1"],
            "traduccion_ejemplo_1": ia["traduccion_ejemplo_1"],
            "ejemplo_visual_2": ia["ejemplo_visual_2"],
            "traduccion_ejemplo_2": ia["traduccion_ejemplo_2"],
            "confianza_ocr": round(chosen["confidence"], 4),
            "timestamp": datetime.now(TZ_MX).isoformat(timespec="seconds"),
        },
        "parametros": {"direccion": direccion, "nivel": nivel,
                       "nueva": nueva, "modelo": config.GEMINI_MODEL},
        "timings_ms": {k: round(v) for k, v in timings.items()},
        "vision": {
            "word": chosen["text"],
            "bbox": chosen["bbox"],
            "fingertip": list(fingertip),
            "distance_px": distance,
            "confidence": chosen["confidence"],
            "index": i,
            "paragraph_id": chosen["para_id"],
            "context": {
                "words_per_side": CONTEXT_WORDS_PER_SIDE,
                "before": [w["text"] for w in window["before"]],
                "after": [w["text"] for w in window["after"]],
                "window_text": window["text"],
                "target_pos": window["target_pos"],
            },
        },
        "audio": audio,
    }
