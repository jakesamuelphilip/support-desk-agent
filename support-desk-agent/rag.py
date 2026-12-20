"""
RAG over a folder of documents.

  text files (.txt .md)        -> read directly
  pictures   (.png .jpg .jpeg) -> read with OCR (Tesseract)
  then: clean -> chunk -> embed (Ollama, free and local) -> search by meaning

Messages go to stderr (not stdout) so this file is safe to use inside an MCP
stdio server, where stdout is reserved for the protocol.
"""

import os
import re
import sys

import numpy as np
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
DEFAULT_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policies")

CHUNK_WORDS = 40  # words per chunk
CHUNK_OVERLAP = 10  # words shared by neighbouring chunks
EMBED_BATCH = 16  # texts per embedding request

TEXT_EXTENSIONS = {".txt", ".md"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def warn(message):
    print(message, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Talking to Ollama
# ---------------------------------------------------------------------------
def ollama_post(path, payload, timeout=300):
    try:
        response = requests.post(f"{OLLAMA_URL}{path}", json=payload, timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        sys.exit(
            f"Cannot reach Ollama at {OLLAMA_URL}.\n"
            "Install it from ollama.com and make sure it is running."
        )
    except requests.exceptions.HTTPError:
        sys.exit(
            f"Ollama returned an error: {response.text}\n"
            f"If the model is missing, run:  ollama pull {payload.get('model')}"
        )
    return response.json()


def embed(texts):
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        data = ollama_post("/api/embed", {"model": EMBED_MODEL, "input": batch})
        vectors.extend(data["embeddings"])
    array = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1  # avoid dividing by zero
    return array / norms  # length 1, so a dot product equals cosine similarity


# ---------------------------------------------------------------------------
# Loading documents (text and OCR)
# ---------------------------------------------------------------------------
def clean_text(raw):
    text = raw.replace("-\n", "")  # re-join words split by a hyphen at a line end
    text = re.sub(r"\s+", " ", text)  # newlines and repeated spaces -> one space
    return text.strip()


def ocr_image(path):
    """Read the text in a picture. Returns "" (with a warning) if OCR is unavailable."""
    try:
        import pytesseract
        from PIL import Image, ImageOps
    except ImportError:
        warn(f"[rag] Skipping {os.path.basename(path)}: install pillow and pytesseract to read images.")
        return ""

    windows_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt" and os.path.exists(windows_path):
        pytesseract.pytesseract.tesseract_cmd = windows_path

    image = ImageOps.grayscale(Image.open(path))
    if image.width < 1200:  # tiny images read badly, so enlarge them
        scale = 1200 / image.width
        image = image.resize((1200, int(image.height * scale)))

    try:
        return clean_text(pytesseract.image_to_string(image))
    except pytesseract.TesseractNotFoundError:
        warn(
            f"[rag] Skipping {os.path.basename(path)}: the Tesseract program is not installed.\n"
            "      (Windows: UB Mannheim installer. Mac: brew install tesseract. Linux: sudo apt install tesseract-ocr)"
        )
        return ""


def load_documents(folder):
    documents = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        extension = os.path.splitext(name)[1].lower()

        if extension in TEXT_EXTENSIONS:
            with open(path, encoding="utf-8") as f:
                text, kind = clean_text(f.read()), "text file"
        elif extension in IMAGE_EXTENSIONS:
            text, kind = ocr_image(path), "image read with OCR"
        else:
            continue

        if text:
            documents.append({"source": name, "kind": kind, "text": text})
    return documents


# ---------------------------------------------------------------------------
# Chunking and the searchable index
# ---------------------------------------------------------------------------
def chunk_words(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    words = text.split()
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


class PolicyIndex:
    def __init__(self, folder=DEFAULT_FOLDER):
        documents = load_documents(folder)
        if not documents:
            sys.exit(f"No readable documents found in {folder}. Run: python setup_sample_data.py")

        self.documents = documents
        self.records = []
        for doc in documents:
            for number, piece in enumerate(chunk_words(doc["text"])):
                self.records.append(
                    {"source": doc["source"], "kind": doc["kind"], "chunk": number, "text": piece}
                )
        self.vectors = embed([r["text"] for r in self.records])

    def search(self, query, k=3):
        query_vector = embed([query])[0]
        scores = self.vectors @ query_vector  # similarity to every chunk
        best = np.argsort(-scores)[:k]
        return [
            {
                "source": self.records[i]["source"],
                "score": round(float(scores[i]), 2),
                "text": self.records[i]["text"],
            }
            for i in best
        ]

    def summary(self):
        return [
            f"{doc['source']} ({doc['kind']}): "
            f"{sum(1 for r in self.records if r['source'] == doc['source'])} chunks"
            for doc in self.documents
        ]
