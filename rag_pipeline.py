"""
rag_pipeline.py
----------------
Core building blocks for a simple Retrieval-Augmented Generation (RAG) system
on the topic of Ancient Egypt (الحضارة المصرية القديمة).

Pipeline stages:
    1. Load documents from a folder of .txt files.
    2. Split each document into overlapping chunks.
    3. Embed each chunk with a multilingual sentence-transformer model
       (works well for both Arabic and English).
    4. Store the embeddings in a FAISS vector index for fast similarity search.
    5. At query time: embed the question, retrieve the top-k most similar
       chunks, then feed them as context to an LLM to generate a grounded answer.

You can run this file directly (python rag_pipeline.py) or import it from the
accompanying Jupyter notebook (Lab7_RAG.ipynb).
"""

import os
import glob
import textwrap
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # supports Arabic + English
CHUNK_SIZE_WORDS = 120
CHUNK_OVERLAP_WORDS = 30
TOP_K = 3


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


# ---------------------------------------------------------------------------
# 1. Load documents
# ---------------------------------------------------------------------------

def load_documents(data_dir: str = DATA_DIR) -> List[Tuple[str, str]]:
    """Read every .txt file in data_dir. Returns list of (filename, text)."""
    docs = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.txt"))):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        docs.append((os.path.basename(path), text))
    return docs


# ---------------------------------------------------------------------------
# 2. Chunk documents
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_WORDS,
               overlap: int = CHUNK_OVERLAP_WORDS) -> List[str]:
    """Simple word-based sliding-window chunker."""
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


def build_chunks(docs: List[Tuple[str, str]]) -> List[Chunk]:
    all_chunks = []
    for filename, text in docs:
        for i, piece in enumerate(chunk_text(text)):
            all_chunks.append(Chunk(text=piece, source=filename, chunk_id=i))
    return all_chunks


# ---------------------------------------------------------------------------
# 3 & 4. Embed chunks and build a FAISS index
# ---------------------------------------------------------------------------

class RAGIndex:
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        print(f"[RAGIndex] Loading embedding model: {model_name} ...")
        self.model = SentenceTransformer(model_name)
        self.chunks: List[Chunk] = []
        self.index = None

    def build(self, chunks: List[Chunk]):
        self.chunks = chunks
        texts = [c.text for c in chunks]
        embeddings = self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=True,
        )
        dim = embeddings.shape[1]
        # Inner product on normalized vectors == cosine similarity
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype("float32"))
        print(f"[RAGIndex] Indexed {len(chunks)} chunks (dim={dim}).")

    def search(self, query: str, k: int = TOP_K) -> List[Tuple[Chunk, float]]:
        if self.index is None:
            raise RuntimeError("Index not built yet. Call .build() first.")
        q_emb = self.model.encode([query], convert_to_numpy=True,
                                   normalize_embeddings=True)
        scores, idxs = self.index.search(q_emb.astype("float32"), k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results


# ---------------------------------------------------------------------------
# 5. Generation step (LLM answer grounded in retrieved context)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "أنت مساعد يجيب على الأسئلة اعتمادًا فقط على المقاطع المرجعية المرفقة "
    "عن الحضارة المصرية القديمة. إذا لم تجد الإجابة في المقاطع، قل بوضوح "
    "إن المعلومة غير متوفرة في المصادر المتاحة. أجب دائمًا باللغة العربية "
    "بأسلوب واضح ومختصر."
)


def build_prompt(query: str, retrieved: List[Tuple[Chunk, float]]) -> str:
    context_blocks = []
    for chunk, score in retrieved:
        context_blocks.append(f"[من الملف: {chunk.source}]\n{chunk.text}")
    context_str = "\n\n---\n\n".join(context_blocks)
    prompt = f"""استخدم المقاطع التالية للإجابة على السؤال في النهاية.

المقاطع المرجعية:
{context_str}

السؤال: {query}

الإجابة:"""
    return prompt


def generate_answer(query: str, retrieved: List[Tuple[Chunk, float]],
                     api_key: str = None) -> str:
    """
    Generate an answer using Groq's free chat completion API (OpenAI-compatible)
    if an API key is available (either passed in or via the GROQ_API_KEY
    environment variable). Falls back to a simple extractive answer (just
    showing the retrieved context) if no key is configured, so the pipeline
    still works end-to-end without any API key at all.

    Groq offers a generous free tier with no credit card required:
    https://console.groq.com/keys
    """
    api_key = api_key or os.getenv("GROQ_API_KEY")
    prompt = build_prompt(query, retrieved)

    if not api_key:
        # Fallback: no LLM available -> return the raw retrieved context
        fallback = ["⚠️ لم يتم ضبط مفتاح Groq API، فيما يلي أقرب المقاطع من المصدر:\n"]
        for chunk, score in retrieved:
            fallback.append(f"- ({chunk.source}, تشابه={score:.2f}): {chunk.text[:300]}...")
        return "\n".join(fallback)

    from openai import OpenAI
    # Groq exposes an OpenAI-compatible endpoint, so we can reuse the same
    # client library and just point it at Groq's base_url instead.
    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()



# ---------------------------------------------------------------------------
# Convenience: end-to-end pipeline
# ---------------------------------------------------------------------------

def build_index_from_data(data_dir: str = DATA_DIR) -> RAGIndex:
    docs = load_documents(data_dir)
    chunks = build_chunks(docs)
    rag_index = RAGIndex()
    rag_index.build(chunks)
    return rag_index


def ask(rag_index: RAGIndex, query: str, k: int = TOP_K, api_key: str = None):
    retrieved = rag_index.search(query, k=k)
    answer = generate_answer(query, retrieved, api_key=api_key)
    return answer, retrieved


if __name__ == "__main__":
    index = build_index_from_data()
    test_questions = [
        "مين بنى الأهرامات وليه؟",
        "إزاي المصريين القدماء كانوا بيحنطوا الموتى؟",
        "مين فك رموز حجر رشيد؟",
    ]
    for q in test_questions:
        print("\n" + "=" * 60)
        print("سؤال:", q)
        answer, retrieved = ask(index, q)
        print("\nالمصادر المسترجعة:")
        for chunk, score in retrieved:
            print(f"  - {chunk.source} (score={score:.3f})")
        print("\nالإجابة:\n", textwrap.fill(answer, width=90))
