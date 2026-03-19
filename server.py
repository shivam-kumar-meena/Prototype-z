from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import requests, os, io, time, hashlib, base64
from dotenv import load_dotenv

from tts_engine import generate_tts
from memory_engine import add_memory, get_all_memories, delete_memory, edit_memory

# =========================================
# ENV
# =========================================

load_dotenv()

MAIN_AI_KEY = os.getenv("GROQ_MAIN_KEY")
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
PORT = int(os.getenv("PORT", 3000))

if not MAIN_AI_KEY:
    raise ValueError("Missing GROQ_MAIN_KEY")

print("🚀 Prototype-X ULTRA ENGINE")

# =========================================
# APP
# =========================================

app = Flask(__name__)
CORS(app)

# =========================================
# CACHE + RATE LIMIT
# =========================================

response_cache = {}
cache_time = {}
CACHE_TTL = 600

req_log = {}
MAX_REQ = 45

def check_rate(ip):
    now = time.time()
    req_log.setdefault(ip, [])
    req_log[ip] = [t for t in req_log[ip] if now - t < 60]

    if len(req_log[ip]) >= MAX_REQ:
        return False

    req_log[ip].append(now)
    return True

# =========================================
# CONVERSATION CONTEXT
# =========================================

conversations = {}
MAX_HISTORY = 6

def get_conv(session):
    return conversations.setdefault(session, [])

def add_conv(session, role, text):
    conv = get_conv(session)
    conv.append({"role": role, "text": text})

    if len(conv) > MAX_HISTORY:
        conv[:] = conv[-MAX_HISTORY:]

def build_context(session):
    conv = get_conv(session)
    return "\n".join([f"{m['role'].upper()}: {m['text']}" for m in conv])

# =========================================
# MEMORY (SMART)
# =========================================

def smart_memory(prompt):
    memories = get_all_memories()
    if not memories:
        return []

    prompt_words = set(prompt.lower().split())
    scored = []

    for mem in memories:
        score = len(prompt_words & set(mem.lower().split()))
        if score > 0:
            scored.append((score, mem))

    scored.sort(reverse=True)
    return [m for _, m in scored[:2]]

# =========================================
# SYSTEM PROMPT
# =========================================

def build_system(mode, language):

    lang_rule = (
        "Reply in Hinglish (mix Hindi + English naturally)."
        if language == "hinglish"
        else "Reply only in clean English."
    )

    return f"""
You are Prototype-X.

{lang_rule}

Personality:
- Smart, helpful
- Natural tone

Mode: {mode}
"""

# =========================================
# AI CALL
# =========================================

def call_ai(system, user):

    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {MAIN_AI_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ],
                "temperature": 0.7,
                "max_tokens": 500
            },
            timeout=30
        )

        if r.status_code != 200:
            print("❌ AI error:", r.text)
            return None

        return r.json()["choices"][0]["message"]["content"]

    except Exception as e:
        print("🔥 AI crash:", e)
        return None

# =========================================
# MAIN ROUTE
# =========================================

@app.route("/ask", methods=["POST"])
def ask():

    data = request.get_json(force=True)
    prompt = data.get("prompt")
    mode = data.get("mode", "neutral")
    language = data.get("language", "hinglish")

    session = request.remote_addr

    if not prompt:
        return jsonify({"answer": "Empty prompt"})

    if not check_rate(session):
        return jsonify({"answer": "Too many requests"})

    # CACHE
    key = hashlib.md5((prompt + mode + language).encode()).hexdigest()
    if key in response_cache and time.time() - cache_time[key] < CACHE_TTL:
        return jsonify({"answer": response_cache[key]})

    context = build_context(session)
    memories = smart_memory(prompt)

    final_prompt = f"""
CONTEXT:
{context}

MEMORY:
{memories}

USER:
{prompt}
"""

    system = build_system(mode, language)
    answer = call_ai(system, final_prompt) or "AI failed"

    add_conv(session, "user", prompt)
    add_conv(session, "assistant", answer)

    response_cache[key] = answer
    cache_time[key] = time.time()

    return jsonify({"answer": answer})

# =========================================
# TTS (🔥 FULL FIX)
# =========================================

tts_cache = {}

@app.route("/tts", methods=["POST"])
def tts():
    try:
        data = request.get_json(force=True)
        text = data.get("text")
        voice = data.get("voice", "alloy")

        if not text:
            return jsonify({"error": "No text"}), 400

        print("🎤 TTS:", text[:50])

        key = hashlib.sha256((voice + text).encode()).hexdigest()

        if key in tts_cache:
            print("⚡ cache hit")
            return send_file(io.BytesIO(tts_cache[key]), mimetype="audio/mpeg")

        audio = generate_tts(text, voice)

        if not audio:
            print("❌ TTS failed")
            return jsonify({"error": "TTS failed"}), 500

        try:
            audio_bytes = base64.b64decode(audio)
        except Exception as e:
            print("❌ decode error:", e)
            return jsonify({"error": "decode fail"}), 500

        tts_cache[key] = audio_bytes

        print("✅ TTS success")

        return send_file(io.BytesIO(audio_bytes), mimetype="audio/mpeg")

    except Exception as e:
        print("🔥 TTS crash:", e)
        return jsonify({"error": "TTS crash"}), 500

# =========================================
# MEMORY ROUTES
# =========================================

@app.route("/memory/list")
def mem_list():
    return jsonify(get_all_memories())

@app.route("/memory/add", methods=["POST"])
def mem_add():
    add_memory(request.json.get("text"))
    return jsonify({"status": "ok"})

@app.route("/memory/delete", methods=["POST"])
def mem_del():
    delete_memory(request.json.get("index"))
    return jsonify({"status": "ok"})

@app.route("/memory/edit", methods=["POST"])
def mem_edit():
    d = request.json
    edit_memory(d.get("index"), d.get("text"))
    return jsonify({"status": "ok"})

# =========================================
# HEALTH
# =========================================

@app.route("/health")
def health():
    return jsonify({"status": "ok"})

# =========================================
# RUN
# =========================================

if __name__ == "__main__":
    print("🔥 Prototype-X LIVE")
    app.run(host="0.0.0.0", port=PORT)