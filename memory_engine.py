import chromadb
from sentence_transformers import SentenceTransformer
import uuid
import logging
import time

logger = logging.getLogger(__name__)

# ====================================
# CONFIG
# ====================================

MAX_MEMORY_ITEMS = 1200
TOP_K_SEARCH = 6

# ====================================
# MODEL
# ====================================

model = SentenceTransformer("all-MiniLM-L6-v2")

# ====================================
# DB
# ====================================

client = chromadb.Client(
    chromadb.config.Settings(
        persist_directory="./memory_db"
    )
)

collection = client.get_or_create_collection(
    name="prototype_memory"
)

# ====================================
# AUTO SAVE DETECTION
# ====================================

def should_save_memory(text):
    if not text:
        return False

    triggers = ["i am", "my", "i like", "i study", "my name", "i love"]
    return any(t in text.lower() for t in triggers)

# ====================================
# CLASSIFICATION
# ====================================

def classify_memory(text):
    t = text.lower()

    if "name" in t:
        return "identity"
    if "study" in t:
        return "education"
    if "gym" in t:
        return "fitness"
    if "goal" in t:
        return "goal"

    return "general"

# ====================================
# IMPORTANCE
# ====================================

def get_importance(text):
    t = text.lower()

    if "name" in t:
        return 10
    if "goal" in t:
        return 9
    if "study" in t:
        return 8

    return 6

# ====================================
# CLEANUP
# ====================================

def cleanup():
    try:
        res = collection.get()
        ids = res["ids"]
        metas = res["metadatas"]

        for i, m in zip(ids, metas):

            age = time.time() - m["timestamp"]

            # remove weak short memories
            if m.get("term") == "short" and age > 86400:
                collection.delete(ids=[i])

    except:
        pass

# ====================================
# ADD MEMORY
# ====================================

def add_memory(text):

    try:
        if not text:
            return

        text = text.strip()

        # duplicate + similar block
        existing = get_all_memories()
        for mem in existing:
            if text.lower() in mem.lower():
                return

        embedding = model.encode(text).tolist()

        collection.add(
            ids=[str(uuid.uuid4())],
            documents=[text],
            embeddings=[embedding],
            metadatas=[{
                "timestamp": time.time(),
                "type": classify_memory(text),
                "importance": get_importance(text),
                "used": 0,
                "confidence": 1,
                "term": "long" if get_importance(text) >= 8 else "short"
            }]
        )

        client.persist()
        cleanup()

        logger.info("🧠 Memory added")

    except Exception as e:
        logger.error(e)

# ====================================
# REINFORCE MEMORY
# ====================================

def reinforce(id, meta):

    try:
        meta["used"] = meta.get("used", 0) + 1
        meta["confidence"] = min(10, meta.get("confidence", 1) + 0.2)

        collection.update(
            ids=[id],
            metadatas=[meta]
        )

    except:
        pass

# ====================================
# SCORING SYSTEM
# ====================================

def score_memory(query, text, meta):

    score = 0

    # importance
    score += meta.get("importance", 5)

    # recency
    age = time.time() - meta["timestamp"]
    score += max(0, 5 - age / 10000)

    # frequency
    score += meta.get("used", 0) * 0.5

    # confidence
    score += meta.get("confidence", 1)

    # keyword match
    if any(word in text.lower() for word in query.lower().split()):
        score += 2

    # noise remove
    if len(text.split()) < 3:
        score -= 5

    return score

# ====================================
# SEARCH MEMORY (SMART)
# ====================================

def search_memory(query):

    try:
        if not query:
            return []

        embedding = model.encode(query).tolist()

        res = collection.query(
            query_embeddings=[embedding],
            n_results=TOP_K_SEARCH,
            include=["documents", "metadatas", "ids"]
        )

        docs = res["documents"][0]
        metas = res["metadatas"][0]
        ids = res["ids"][0]

        combined = list(zip(docs, metas, ids))

        # scoring
        combined.sort(
            key=lambda x: score_memory(query, x[0], x[1]),
            reverse=True
        )

        selected = []

        for d, m, i in combined[:3]:

            reinforce(i, m)

            selected.append(d)

        print("🧠 MEMORY USED:", selected)

        return selected

    except Exception as e:
        logger.error(e)
        return []

# ====================================
# GET ALL
# ====================================

def get_all_memories():
    try:
        return collection.get().get("documents", [])
    except:
        return []

# ====================================
# DELETE
# ====================================

def delete_memory(index):
    try:
        ids = collection.get()["ids"]
        if index < len(ids):
            collection.delete(ids=[ids[index]])
            client.persist()
    except:
        pass

# ====================================
# EDIT
# ====================================

def edit_memory(index, text):
    try:
        ids = collection.get()["ids"]

        if index < len(ids):
            emb = model.encode(text).tolist()

            collection.update(
                ids=[ids[index]],
                documents=[text],
                embeddings=[emb]
            )

            client.persist()
    except:
        pass