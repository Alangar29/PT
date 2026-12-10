# -*- coding: utf-8 -*-
"""Sintesis de voz con Google Cloud Text-to-Speech (voces Neural2, MP3)."""
import config

_client = None


class TTSError(Exception):
    def __init__(self, detail=""):
        super().__init__("tts_error")
        self.code = "tts_error"
        self.detail = detail


def get_client():
    global _client
    if _client is None:
        from google.cloud import texttospeech
        _client = texttospeech.TextToSpeechClient()
    return _client


def synthesize(text: str, lang: str, client=None) -> bytes:
    """lang: 'es' o 'en' (idioma de la traduccion). Devuelve bytes MP3."""
    from google.cloud import texttospeech

    client = client or get_client()
    try:
        response = client.synthesize_speech(
            input=texttospeech.SynthesisInput(text=text),
            voice=texttospeech.VoiceSelectionParams(
                language_code=config.TTS_LANG_CODES[lang],
                name=config.TTS_VOICES[lang],
            ),
            audio_config=texttospeech.AudioConfig(
                audio_encoding=texttospeech.AudioEncoding.MP3
            ),
        )
    except Exception as exc:
        raise TTSError(f"{type(exc).__name__}: {exc}")
    return response.audio_content
