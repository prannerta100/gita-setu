"""
Build the embedding index from the raw gita.jsonl dataset.
Run once: poetry run python index_builder.py

Requires env vars:
  LLM_PROXY_URL   — OpenAI-compatible API base URL
  LLM_PROXY_TOKEN — Bearer token for the API
"""

import json
import os
import pickle

import numpy as np
from openai import OpenAI

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RAW_PATH = os.path.join(DATA_DIR, "gita.jsonl")
VERSES_PATH = os.path.join(DATA_DIR, "verses.json")
INDEX_PATH = os.path.join(DATA_DIR, "embeddings.pkl")

EMBEDDING_MODEL = "openai/text-embedding-3-large"
BATCH_SIZE = 50

COMMENTATOR_KEYS = [
    "tej", "siva", "purohit", "chinmay", "san", "adi", "gambir",
    "madhav", "anand", "rams", "raman", "abhinav", "sankar",
    "jaya", "vallabh", "ms", "srid", "dhan", "venkat", "puru",
    "neel", "prabhu",
]


def extract_commentaries(row):
    commentaries = []
    for key in COMMENTATOR_KEYS:
        entry = row.get(key)
        if not isinstance(entry, dict):
            continue
        author = entry.get("author", key)
        texts = {}
        if entry.get("et"):
            texts["en"] = entry["et"].strip()
        if entry.get("ec"):
            texts["en_commentary"] = entry["ec"].strip()
        if entry.get("ht"):
            texts["hi"] = entry["ht"].strip()
        if entry.get("hc"):
            texts["hi_commentary"] = entry["hc"].strip()
        if entry.get("sc"):
            texts["sa_commentary"] = entry["sc"].strip()
        if texts:
            commentaries.append({"author": author, **texts})
    return commentaries


def build_search_text(verse):
    parts = [verse["slok"], verse["transliteration"]]
    for c in verse["commentaries"]:
        if c.get("en"):
            parts.append(c["en"])
        if c.get("hi"):
            parts.append(c["hi"])
    return " ".join(parts)[:8000]


def get_embeddings(client, texts):
    all_embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        batch_embs = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embs)
        print(f"  Embedded {min(i + BATCH_SIZE, len(texts))}/{len(texts)}")
    return np.array(all_embeddings, dtype="float32")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    proxy_url = os.environ.get("LLM_PROXY_URL")
    proxy_token = os.environ.get("LLM_PROXY_TOKEN")
    if not proxy_url or not proxy_token:
        raise RuntimeError("Set LLM_PROXY_URL and LLM_PROXY_TOKEN env vars")

    client = OpenAI(base_url=proxy_url, api_key=proxy_token)

    if not os.path.exists(RAW_PATH):
        print(f"ERROR: {RAW_PATH} not found.")
        print("Download it with:")
        print('  curl -L -o data/gita.jsonl "https://huggingface.co/datasets/Voider22/bhagavad-gita-verses-sanskrit-translations/resolve/main/data/gita.jsonl"')
        return

    print("Loading raw dataset...")
    verses = []
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            verse = {
                "id": row["_id"],
                "chapter": row["chapter"],
                "verse": row["verse"],
                "slok": row["slok"],
                "transliteration": row.get("transliteration", ""),
                "commentaries": extract_commentaries(row),
            }
            verses.append(verse)

    print(f"Loaded {len(verses)} verses.")

    print("Saving verses.json...")
    with open(VERSES_PATH, "w", encoding="utf-8") as f:
        json.dump(verses, f, ensure_ascii=False, indent=1)

    print("Building embeddings via API...")
    texts = [build_search_text(v) for v in verses]
    embeddings = get_embeddings(client, texts)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    print("Saving index...")
    with open(INDEX_PATH, "wb") as f:
        pickle.dump(embeddings, f)

    print(f"Done. {len(verses)} verses embedded. Shape: {embeddings.shape}")


if __name__ == "__main__":
    main()
