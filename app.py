"""
Gita Setu — Bhagavad Gita Q&A server.

Requires env vars:
  LLM_PROXY_URL   — OpenAI-compatible API base URL
  LLM_PROXY_TOKEN — Bearer token for the API

Usage: poetry run python app.py
"""

import json
import os
import pickle
import re

import numpy as np
from flask import Flask, jsonify, render_template, request
from openai import OpenAI

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
VERSES_PATH = os.path.join(DATA_DIR, "verses.json")
INDEX_PATH = os.path.join(DATA_DIR, "embeddings.pkl")
EMBEDDING_MODEL = "openai/text-embedding-3-large"
CHAT_MODEL = "google/gemini-2.5-flash"
TOP_K = 5

app = Flask(__name__)

client = None
embeddings = None
verses = None


def load_resources():
    global client, embeddings, verses

    proxy_url = os.environ.get("LLM_PROXY_URL")
    proxy_token = os.environ.get("LLM_PROXY_TOKEN")
    if not proxy_url or not proxy_token:
        raise RuntimeError("Set LLM_PROXY_URL and LLM_PROXY_TOKEN env vars")

    if not os.path.exists(VERSES_PATH) or not os.path.exists(INDEX_PATH):
        raise RuntimeError(
            "Index not built. Run: poetry run python index_builder.py"
        )

    print("Loading embeddings...")
    with open(INDEX_PATH, "rb") as f:
        embeddings = pickle.load(f)

    print("Loading verses...")
    with open(VERSES_PATH, "r", encoding="utf-8") as f:
        verses = json.load(f)

    print("Configuring API client...")
    client = OpenAI(base_url=proxy_url, api_key=proxy_token)

    print(f"Ready. {len(verses)} verses indexed.")


def retrieve(query, k=TOP_K):
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    q_emb = np.array(response.data[0].embedding, dtype="float32")
    q_emb = q_emb / np.linalg.norm(q_emb)

    scores = embeddings @ q_emb
    top_indices = scores.argsort()[-k:][::-1]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            v = verses[idx]
            results.append({**v, "score": float(scores[idx])})
    return results


def format_context_for_llm(retrieved_verses):
    parts = []
    for v in retrieved_verses:
        section = f"### {v['id']} (Chapter {v['chapter']}, Verse {v['verse']})\n"
        section += f"**Sanskrit:** {v['slok']}\n"
        section += f"**Transliteration:** {v['transliteration']}\n\n"
        section += "**Commentaries:**\n"
        for c in v["commentaries"]:
            author = c["author"]
            if c.get("en"):
                section += f"- {author} (English): {c['en']}\n"
            if c.get("en_commentary"):
                section += f"- {author} (English Commentary): {c['en_commentary']}\n"
            if c.get("hi"):
                section += f"- {author} (Hindi): {c['hi']}\n"
            if c.get("hi_commentary"):
                section += f"- {author} (Hindi Commentary): {c['hi_commentary']}\n"
        parts.append(section)
    return "\n---\n".join(parts)


SYSTEM_PROMPT = """You are a scholar of the Bhagavad Gita. Given a user's question and the top matching shlokas with their commentaries from various acharyas, synthesize a clear answer.

You MUST respond with valid JSON in exactly this format:
{
  "english": "Your synthesized answer in English. Cite commentators inline like [Shankaracharya] or [Swami Sivananda on 2.47].",
  "hindi": "The same answer translated into Hindi. Use the same citation style.",
  "citations": [
    {"verse": "2.47", "commentator": "Author Name", "relevant_excerpt": "The specific excerpt you drew from"},
    ...
  ]
}

Rules:
- The english and hindi fields should be comprehensive but concise (200-400 words each).
- Cite at least 2-3 different commentators.
- The citations array should list every commentator+verse pair you referenced.
- relevant_excerpt should be a direct quote or close paraphrase from the commentary provided.
- Do NOT include markdown formatting inside the JSON strings.
- Do NOT wrap the JSON in code blocks. Return raw JSON only."""


def synthesize(query, retrieved_verses):
    context = format_context_for_llm(retrieved_verses)
    user_prompt = f"""Question: {query}

{context}

Based on the above shlokas and commentaries, answer the question. Return JSON only."""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        response_format={"type": "json_object"},
    )

    text = response.choices[0].message.content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    return json.loads(text)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "Empty query"}), 400

    try:
        retrieved = retrieve(query, TOP_K)
    except Exception as e:
        return jsonify({"error": f"Retrieval failed: {str(e)}"}), 502

    try:
        answer = synthesize(query, retrieved)
    except (json.JSONDecodeError, Exception) as e:
        return jsonify({
            "error": f"LLM response parsing failed: {str(e)}",
            "retrieved": retrieved,
        }), 502

    return jsonify({
        "answer": answer,
        "retrieved": retrieved,
    })


if __name__ == "__main__":
    load_resources()
    app.run(host="0.0.0.0", port=8080, debug=False)
