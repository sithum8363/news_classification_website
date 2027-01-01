"""Six-class news API for CPU hosting. Run bash build.sh before starting Gunicorn."""
from pathlib import Path
import os
import threading
import time
from functools import lru_cache
from html import unescape

import requests
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024
CORS(app, origins=os.getenv("CORS_ORIGIN", "*"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
NEWS_URL = "https://hirunews.lk/api/fetch_en_news.php"
CACHE_SECONDS = 300
MAX_ARTICLES = min(100, max(1, int(os.getenv("MAX_ARTICLES", "100"))))
BATCH_SIZE = 2
_inference_lock = threading.Lock()
_feed_lock = threading.Lock()
_cached_rows = []
_expiry = 0.0


@lru_cache(maxsize=1)
def load_model():
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    folder = Path(__file__).resolve().parent / "runtime_model"
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(folder / "news.onnx"), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    return np, tokenizer, session


def classify(texts):
    if not texts:
        return []
    results = []
    with _inference_lock:
        np, tokenizer, model = load_model()
        for start in range(0, len(texts), BATCH_SIZE):
            encoded = tokenizer.encode_batch(texts[start:start+BATCH_SIZE])
            inputs = {
                "input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
            }
            logits = model.run(["logits"], inputs)[0]
            if logits.shape != (len(encoded), 6) or not np.isfinite(logits).all():
                raise RuntimeError("Invalid model output")
            scores = np.exp(logits - logits.max(axis=1, keepdims=True))
            scores /= scores.sum(axis=1, keepdims=True)
            for score in scores:
                results.append({"category": int(score.argmax()),
                                "confidence": round(float(score.max()), 6)})
    return results


def fetch_articles():
    rows, seen = [], set()
    with requests.Session() as session:
        for page in range(1, 20):
            if page > 1:
                time.sleep(1)
            try:
                response = session.get(
                    NEWS_URL, params={"page": page, "category": "General"},
                    timeout=(5, 12)
                )
                response.raise_for_status()
                items = response.json()
                if not isinstance(items, list):
                    raise ValueError("Unexpected Hiru News response")
            except (requests.RequestException, ValueError) as exc:
                if not rows:
                    raise FeedUnavailable("Cannot load Hiru News") from exc
                app.logger.warning("Returning partial news feed after page %d failed", page)
                break

            if not items:
                break
            added = 0
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    article_id = int(item["eng_art_id"])
                except (KeyError, ValueError, TypeError):
                    continue
                title = unescape(str(item.get("eng_title") or "")).strip()
                story = unescape(str(item.get("eng_story") or "")).strip()
                if article_id in seen or not (title or story):
                    continue
                seen.add(article_id)
                rows.append({"id": article_id, "headline": title, "summary": story,
                             "source": "Hiru News"})
                added += 1
                if len(rows) >= MAX_ARTICLES:
                    return rows
            if not added:
                break
    return rows


class FeedUnavailable(Exception):
    pass


def get_feed():
    global _cached_rows, _expiry
    with _feed_lock:
        if time.monotonic() < _expiry:
            return _cached_rows
        rows = fetch_articles()
        predictions = classify([row["headline"] + " " + row["summary"] for row in rows])
        for row, prediction in zip(rows, predictions):
            row.update(prediction)
        _cached_rows = rows
        _expiry = time.monotonic() + CACHE_SECONDS
        return rows


@app.errorhandler(FeedUnavailable)
def handle_feed_error(error):
    return jsonify(error=str(error)), 502


@app.get("/")
def home():
    return "News API Running"


@app.post("/predict")
def predict():
    body = request.get_json(silent=True)
    text = body.get("text") if isinstance(body, dict) else None
    if not isinstance(text, str) or not text.strip():
        return jsonify(error="Send a JSON object with a nonempty text field."), 400
    return jsonify(classify([text.strip()])[0])


@app.route("/news", methods=["GET", "POST"])
def news():
    return jsonify(get_feed())


@app.get("/news/<int:article_id>")
def get_article(article_id):
    for row in get_feed():
        if row["id"] == article_id:
            return jsonify(**row, content=row["summary"])
    return jsonify(error="Article ID not found in the current feed."), 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "10000")), debug=False)
