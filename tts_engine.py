import requests
import base64
import hashlib
import time
import logging
import threading
import random
import os

logger = logging.getLogger(__name__)

# =========================================
# CONFIG
# =========================================

TTS_URL = "https://api.groq.com/openai/v1/audio/speech"
API_KEY = os.getenv("GROQ_MAIN_KEY")

SUPPORTED_VOICES = [
    "alloy","nova","onyx","echo","fable"
]

MAX_TEXT_LENGTH = 800
CACHE_TTL = 3600
MAX_CACHE_ITEMS = 200

# =========================================
# CACHE
# =========================================

tts_cache = {}
cache_time = {}
cache_lock = threading.Lock()

# =========================================
# HASH
# =========================================

def make_hash(text, voice):
    return hashlib.sha256(f"{voice}:{text}".encode()).hexdigest()

# =========================================
# CLEAN CACHE
# =========================================

def clean_cache():
    now = time.time()

    with cache_lock:
        expired = [
            k for k in cache_time
            if now - cache_time[k] > CACHE_TTL
        ]

        for k in expired:
            tts_cache.pop(k, None)
            cache_time.pop(k, None)

# =========================================
# NORMALIZE
# =========================================

def normalize_text(text):
    if not text:
        return ""

    text = " ".join(text.strip().split())

    if len(text) > MAX_TEXT_LENGTH:
        text = text[:MAX_TEXT_LENGTH]

    return text

# =========================================
# VOICE SWITCH (SMART)
# =========================================

def get_fallback_voice(current):
    others = [v for v in SUPPORTED_VOICES if v != current]
    return random.choice(others) if others else current

# =========================================
# MAIN TTS FUNCTION
# =========================================

def generate_tts(text, voice="alloy"):

    text = normalize_text(text)

    if not text:
        return None

    if voice not in SUPPORTED_VOICES:
        voice = "alloy"

    cache_key = make_hash(text, voice)

    # ===== CACHE HIT =====
    with cache_lock:
        if cache_key in tts_cache:
            if time.time() - cache_time[cache_key] < CACHE_TTL:
                logger.info("⚡ TTS cache hit")
                return tts_cache[cache_key]

    if len(tts_cache) > MAX_CACHE_ITEMS:
        clean_cache()

    retries = 3
    current_voice = voice

    for attempt in range(retries):

        try:
            logger.info(f"🎤 TTS try {attempt+1} | voice={current_voice}")

            r = requests.post(
                TTS_URL,
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "playai-tts",
                    "input": text,
                    "voice": current_voice
                },
                timeout=25
            )

            # RATE LIMIT
            if r.status_code == 429:
                logger.warning("⚠️ Rate limit → switching voice")
                current_voice = get_fallback_voice(current_voice)
                time.sleep(1 + random.random())
                continue

            if r.status_code != 200:
                logger.error("❌ API error: %s", r.text)
                continue

            data = r.json()

            if "data" not in data:
                logger.error("❌ Invalid response")
                continue

            audio_base64 = data["data"]

            with cache_lock:
                tts_cache[cache_key] = audio_base64
                cache_time[cache_key] = time.time()

            logger.info("✅ TTS success")

            return audio_base64

        except requests.exceptions.Timeout:
            logger.warning("⏱ Timeout")

        except Exception as e:
            logger.error("🔥 TTS crash: %s", e)

        time.sleep(0.8 + random.random())

    logger.error("❌ TTS failed completely")
    return None