"""
src/retrieval/scripture_ingest.py

Multilingual scripture ingestion:
  - English / Hindi / Sanskrit PDFs
  - Devanagari-aware text handling
  - Shloka-aware and chapter-aware splitting
  - Topic inference
  - Ingests into a separate ChromaDB collection: vedic_scriptures
"""

import re
import fitz  # pymupdf
from pathlib import Path
from dataclasses import dataclass, field
from loguru import logger
import chromadb
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv

load_dotenv()

# ── Shloka / Chapter boundary patterns ───────────────────────────────────────
SHLOKA_END       = re.compile(r"[।॥]")
VERSE_NUMBERED   = re.compile(r"\b\d{1,3}[-–.]\d{1,3}\b")       # e.g. 1.23, 4-15
CHAPTER_DEVANAG  = re.compile(r"अध्याय\s*\d+")
CHAPTER_ENGLISH  = re.compile(r"Chapter\s+\d+", re.IGNORECASE)

# ── Topic keyword map ─────────────────────────────────────────────────────────
TOPIC_KEYWORDS: dict[str, list[str]] = {
    "yoga": [
        "yoga", "योग", "rajayoga", "राजयोग",
        "dhana yoga", "धन योग"
    ],
    "dasha": [
        "dasha", "दशा", "mahadasha",
        "vimshottari", "विंशोत्तरी"
    ],
    "graha": [
        "graha", "ग्रह", "planet",
        "surya", "chandra", "mangal",
        "budha", "guru", "shukra", "shani"
    ],
    "house": [
        "bhava", "भाव", "house",
        "lagna", "ascendant",
        "दशम", "सप्तम", "एकादश"
    ],
    "nakshatra": [
        "nakshatra", "नक्षत्र",
        "asterism", "lunar mansion"
    ],
    "marriage": [
        "marriage", "spouse", "vivah",
        "विवाह", "7th house", "kalatra",
        "कलत्र", "पति", "पत्नी"
    ],
    "karma": [
        "karma", "कर्म", "कर्मस्थान",
        "दशम", "10th house",
        "career", "profession",
        "authority", "rajya", "राज्य",
        "fate", "destiny", "dharma", "धर्म"
    ],
    "wealth": [
        "wealth", "धन", "लाभ",
        "income", "gains",
        "11th house", "profit"
    ],
    "remedies": [
        "remedy", "mantra", "upay",
        "उपाय", "gemstone", "ratna"
    ],
    "transit": [
        "transit", "gochara",
        "गोचर", "sade sati"
    ],
    "divisional": [
        "navamsa", "D9", "D10",
        "varga", "divisional"
    ],
}


@dataclass
class ScriptureChunk:
    text: str
    book: str
    page: int
    language: str
    topic: list[str]
    chunk_type: str = "scripture"
    source: str = ""

    def to_metadata(self) -> dict:
        return {
            "chunk_type": "scripture",
            "book": self.book,
            "page": str(self.page),
            "language": self.language,
            "topic": ",".join(self.topic) if self.topic else "general",
            "source": self.source,
        }


# ── Language Detection ────────────────────────────────────────────────────────

def detect_language(text: str) -> str:
    """Simple heuristic — checks Unicode block presence."""
    devanagari = sum(1 for c in text if "\u0900" <= c <= "\u097f")
    total      = max(len(text), 1)
    if devanagari / total > 0.15:
        return "sanskrit_hindi"
    return "english"


# ── Shloka-Aware Chunker ──────────────────────────────────────────────────────

def split_shlokas(text: str, min_len: int = 60, max_len: int = 600) -> list[str]:
    """
    Split text by shloka boundaries (।॥) first, then fall back
    to sentence / paragraph boundaries for English content.
    Groups short shlokas into larger chunks for embedding quality.
    """
    chunks: list[str] = []

    if SHLOKA_END.search(text):
        # Sanskrit / Hindi — split on verse markers
        parts = re.split(r"[।॥]+", text)
    else:
        # English — split on double newlines / sentence ends
        parts = re.split(r"\n{2,}|(?<=[.!?])\s+(?=[A-Z])", text)

    buffer = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(buffer) + len(part) < max_len:
            buffer = (buffer + " " + part).strip()
        else:
            if len(buffer) >= min_len:
                chunks.append(buffer)
            buffer = part

    if len(buffer) >= min_len:
        chunks.append(buffer)

    return chunks


# ── Topic Inference ───────────────────────────────────────────────────────────

def infer_topics(text: str) -> list[str]:
    text_lower = text.lower()
    return [
        topic for topic, keywords in TOPIC_KEYWORDS.items()
        if any(kw in text_lower for kw in keywords)
    ] or ["general"]


# ── PDF Extractor ─────────────────────────────────────────────────────────────

def extract_scripture_pdf(path: str) -> list[dict]:
    """
    Extract pages from a scripture PDF.
    Preserves Devanagari characters — pymupdf handles Unicode natively.
    """
    doc   = fitz.open(path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text("text")
        # Normalize whitespace but preserve Devanagari
        text = re.sub(r" {2,}", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) > 50:
            pages.append({"page": i + 1, "text": text})
    logger.info(f"  {Path(path).name}: {len(pages)} pages extracted")
    return pages


# ── Main Scripture Ingester ───────────────────────────────────────────────────

class ScriptureIngester:
    """
    Ingests Vedic scripture PDFs into a dedicated ChromaDB collection.

    Collections:
      vedic_knowledge  — chart chunks (already exists)
      vedic_scriptures — scripture chunks (created here)

    Usage:
        ingester = ScriptureIngester()
        ingester.ingest_directory("data/raw/classical_texts")
    """

    COLLECTION_NAME = "vedic_scriptures"

    def __init__(
        self,
        db_path: str = None,
        embedding_model: str = None,
    ):
        db_path = db_path or os.getenv("CHROMA_DB_PATH", "./data/chroma_db")
        emb     = embedding_model or os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

        self.embedder   = SentenceTransformer(emb)
        self.client     = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"ScriptureIngester ready | collection: {self.COLLECTION_NAME}")

    def ingest_directory(self, directory: str):
        path  = Path(directory)
        pdfs  = list(path.rglob("*.pdf"))
        txts  = list(path.rglob("*.txt"))
        files = pdfs + txts
        logger.info(f"Found {len(files)} scripture files in {directory}")

        all_chunks: list[ScriptureChunk] = []
        for fp in files:
            chunks = self._process_file(fp)
            all_chunks.extend(chunks)
            logger.info(f"  {fp.name}: {len(chunks)} chunks")

        self._upsert(all_chunks)
        logger.success(f"Scripture ingestion done. Total: {len(all_chunks)} chunks.")
        return len(all_chunks)

    def ingest_file(self, path: str) -> int:
        chunks = self._process_file(Path(path))
        self._upsert(chunks)
        return len(chunks)

    # ── Private ──────────────────────────────────────────────────────────────

    def _process_file(self, fp: Path) -> list[ScriptureChunk]:
        book = fp.stem.replace("_", " ").title()

        try:
            if fp.suffix.lower() == ".pdf":
                pages = extract_scripture_pdf(str(fp))
            else:
                text = fp.read_text(encoding="utf-8", errors="ignore")
                pages = [{"page": 1, "text": text}]
        except Exception as e:
            logger.error(f"Failed to read {fp.name}: {e}")
            return []

        chunks = []

        for page_data in pages:
            text = page_data["text"]

            # ✅ NEW CLEANUP BLOCK
            text = re.sub(r"\n+", " ", text)
            text = re.sub(r"\s{2,}", " ", text)
            text = re.sub(r"[|]+", " ", text)
            text = text.strip()

            language = detect_language(text)
            pieces = split_shlokas(text)

            for piece in pieces:
                piece = piece.strip()
                if len(piece) < 30:   # skip garbage fragments
                    continue

                chunks.append(ScriptureChunk(
                    text=piece,
                    book=book,
                    page=page_data["page"],
                    language=language,
                    topic=infer_topics(piece),
                    source=fp.name,
                ))

        return chunks

    def _upsert(self, chunks: list[ScriptureChunk], batch_size: int = 100):
        if not chunks:
            return
        texts = [c.text for c in chunks]
        logger.info(f"Embedding {len(texts)} scripture chunks...")
        embeddings = self.embedder.encode(
            texts, normalize_embeddings=True, show_progress_bar=True
        ).tolist()

        existing = self.collection.count()
        for i in range(0, len(chunks), batch_size):
            batch     = chunks[i:i + batch_size]
            batch_emb = embeddings[i:i + batch_size]
            ids       = [f"scr_{existing + i + j}" for j in range(len(batch))]
            self.collection.add(
                documents  =[c.text for c in batch],
                embeddings =batch_emb,
                metadatas  =[c.to_metadata() for c in batch],
                ids        =ids,
            )
        logger.success(
    f"Inserted {len(chunks)} chunks | "
    f"Collection count = {self.collection.count()}"
)

    def query(
    self,
    question: str,
    top_k: int = 5,
    score_threshold: float = None,
    topic: str = None,
):
        result = self.collection.query(
            query_texts=[question],
            n_results=top_k,
        )

        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result.get("distances", [[0.0] * len(docs)])[0]

        results = []

        for doc, meta, dist in zip(docs, metas, dists):
            score = float(dist) if dist is not None else 0.0

            # lightweight optional topic match
            if topic:
                topic_meta = meta.get("topic", "")
                if topic.lower() not in topic_meta.lower():
                    continue

            if score_threshold is not None and score < score_threshold:
                continue

            results.append({
                "text": doc,
                "metadata": meta,
                "score": score,
            })

        return results

    @staticmethod
    def _build_filter(topic: str, language: str) -> dict | None:
        conds = []
        if topic:
            conds.append({"topic": {"$contains": topic}})
        if language:
            conds.append({"language": {"$eq": language}})
        if not conds:
            return None
        return conds[0] if len(conds) == 1 else {"$and": conds}

    def stats(self) -> dict:
        return {"total_scripture_chunks": self.collection.count()}
