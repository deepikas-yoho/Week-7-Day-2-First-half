"""
Week 7 - Day 2 (First Half): BM25 vs Vector search, and Hybrid search with RRF

Install:
    pip install rank_bm25 sentence-transformers numpy pypdf qdrant-client

Run:
    python hybrid_search.py
"""
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DOCS_FOLDER = Path("docs")      # same 5 documents you indexed on Day 1
TOP_K = 3                       # hit@3
CANDIDATES = 20                 # depth of each ranked list fed into RRF
RRF_K = 60

# ----------------------------------------------------------------------------
# 1. Load chunks
#    Replace load_chunks() with your own Day 1 loader/chunker if you have one,
#    e.g.  from indexing import load_documents, chunk_text
# ----------------------------------------------------------------------------
def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, size: int = 500, overlap: int = 80):
    text = re.sub(r"\s+", " ", text).strip()
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step) if text[i:i + size].strip()]


def load_chunks():
    chunks = []
    for f in sorted(DOCS_FOLDER.glob("*")):
        if f.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue
        for n, c in enumerate(chunk_text(read_file(f))):
            chunks.append({"id": len(chunks), "source": f.name, "chunk_no": n, "text": c})
    return chunks


chunks = load_chunks()
texts = [c["text"] for c in chunks]
print(f"Loaded {len(chunks)} chunks from {DOCS_FOLDER}/")

# ----------------------------------------------------------------------------
# 2. Test questions
#    'gold' = a lowercase phrase that appears ONLY in the correct chunk.
#    A retrieved chunk counts as a hit if it contains that phrase.
#    EDIT these 12 to match YOUR documents.
# ----------------------------------------------------------------------------
QUESTIONS = [
    # ---- 6 exact-term questions (policy codes, names, numbers) ----
    {"q": "What does policy HR-204 say?",                  "type": "exact",    "gold": "hr-204"},
    {"q": "Who is Priya Raman?",                           "type": "exact",    "gold": "priya raman"},
    {"q": "What is the limit of 15000 INR?",               "type": "exact",    "gold": "15000"},
    {"q": "What is section 4.2 about?",                    "type": "exact",    "gold": "4.2"},
    {"q": "What is form IT-77 used for?",                  "type": "exact",    "gold": "it-77"},
    {"q": "What is the deadline of 30 days?",              "type": "exact",    "gold": "30 days"},
    # ---- 6 meaning-based questions ----
    {"q": "How do I get time off when I am sick?",         "type": "semantic", "gold": "sick leave"},
    {"q": "What happens if I work from home?",             "type": "semantic", "gold": "remote work"},
    {"q": "How are employees rewarded for good work?",     "type": "semantic", "gold": "bonus"},
    {"q": "What should I do if my laptop is stolen?",      "type": "semantic", "gold": "lost or stolen"},
    {"q": "How can I claim travel costs?",                 "type": "semantic", "gold": "reimbursement"},
    {"q": "What is the process for quitting the company?", "type": "semantic", "gold": "resignation"},
]

# ----------------------------------------------------------------------------
# 3. BM25 retriever
# ----------------------------------------------------------------------------
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")   # keeps "hr-204", "4.2" intact


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


bm25 = BM25Okapi([tokenize(t) for t in texts])


def bm25_rank(query: str, n: int = CANDIDATES):
    scores = bm25.get_scores(tokenize(query))
    return list(np.argsort(scores)[::-1][:n])


# ----------------------------------------------------------------------------
# 4. Vector retriever
# ----------------------------------------------------------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def vector_rank(query: str, n: int = CANDIDATES):
    q = model.encode([query], normalize_embeddings=True)[0]
    return list(np.argsort(chunk_emb @ q)[::-1][:n])


# ----------------------------------------------------------------------------
# 5. Reciprocal Rank Fusion (with optional weights)
# ----------------------------------------------------------------------------
def rrf(rankings, k: int = RRF_K, weights=None):
    """
    rankings : list of ranked id-lists, e.g. [bm25_ids, vector_ids]
    score(d) = sum_i  w_i * 1 / (k + rank_i(d))    (rank starts at 1)
    returns  : list of ids sorted by fused score (best first)
    """
    weights = weights or [1.0] * len(rankings)
    scores = {}
    for w, ranking in zip(weights, rankings):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w * (1.0 / (k + rank))
    return [d for d, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def hybrid_rank(query: str, w_bm25: float = 0.5):
    """w_bm25 = weight of BM25; vector gets (1 - w_bm25)."""
    return rrf([bm25_rank(query), vector_rank(query)], weights=[w_bm25, 1 - w_bm25])


# ----------------------------------------------------------------------------
# 6. Evaluation helpers
# ----------------------------------------------------------------------------
def is_hit(ranked_ids, gold: str, k: int = TOP_K) -> bool:
    return any(gold.lower() in texts[i].lower() for i in ranked_ids[:k])


def hit_rate(rank_fn, questions=QUESTIONS) -> float:
    return sum(is_hit(rank_fn(q["q"]), q["gold"]) for q in questions) / len(questions)


# ----------------------------------------------------------------------------
# TASK 1: side-by-side table
# ----------------------------------------------------------------------------
def task1():
    print("\n" + "=" * 92)
    print("TASK 1 - BM25 vs Vector (top 3)")
    print("=" * 92)
    print(f"{'#':<3}{'Question':<50}{'Type':<10}{'BM25 hit':<10}{'Vector hit':<10}")
    print("-" * 92)
    rows = []
    for i, q in enumerate(QUESTIONS, 1):
        b = is_hit(bm25_rank(q["q"]), q["gold"])
        v = is_hit(vector_rank(q["q"]), q["gold"])
        rows.append((q["type"], b, v))
        print(f"{i:<3}{q['q'][:48]:<50}{q['type']:<10}{'YES' if b else 'NO':<10}{'YES' if v else 'NO':<10}")

    for t in ("exact", "semantic"):
        sub = [r for r in rows if r[0] == t]
        print(f"  {t:<9} -> BM25 {sum(r[1] for r in sub)}/{len(sub)} | Vector {sum(r[2] for r in sub)}/{len(sub)}")

    print("\nWhere each method wins (edit after seeing YOUR table):")
    print("1. BM25 wins on exact terms - policy codes, names and numbers like 'HR-204' match literally.")
    print("2. BM25 fails on paraphrases - 'sick' will not match 'medical leave' without shared words.")
    print("3. Vector search wins on meaning - it links 'quitting' to 'resignation' with no shared keywords.")
    print("4. Vector search is weak on rare IDs/numbers - embeddings blur 'HR-204' with 'HR-205'.")


# ----------------------------------------------------------------------------
# TASK 2: RRF hybrid + weights
# ----------------------------------------------------------------------------
def task2():
    print("\n" + "=" * 92)
    print("TASK 2 - Hybrid search with RRF (k=60)")
    print("=" * 92)

    bm = hit_rate(bm25_rank)
    ve = hit_rate(vector_rank)
    hy = hit_rate(lambda q: hybrid_rank(q, 0.5))
    print(f"Hit@3: BM25 {bm:.2f} | Vector {ve:.2f} | Hybrid {hy:.2f}")

    print("\nWeight experiment (weight = BM25 share, vector = 1 - weight):")
    results = {}
    for w in (0.3, 0.5, 0.7):
        results[w] = hit_rate(lambda q, w=w: hybrid_rank(q, w))
        ex = hit_rate(lambda q, w=w: hybrid_rank(q, w), [q for q in QUESTIONS if q["type"] == "exact"])
        se = hit_rate(lambda q, w=w: hybrid_rank(q, w), [q for q in QUESTIONS if q["type"] == "semantic"])
        print(f"  w_bm25={w}: Hit@3 = {results[w]:.2f}   (exact {ex:.2f} | semantic {se:.2f})")

    # pick the best; on ties prefer 0.5 (most balanced)
    best = max(results, key=lambda w: (results[w], -abs(w - 0.5)))
    print(f"\nChosen default: w_bm25 = {best}")
    print("Justification (edit with YOUR numbers): it gave the best Hit@3 on the 12 questions, and on ties")
    print("0.5 is preferred because real users mix exact-code and meaning-based queries, so neither")
    print("retriever should dominate. RRF uses ranks (not raw scores), so BM25 and cosine scores need no")
    print("normalisation.")


# ----------------------------------------------------------------------------
# BONUS: Qdrant built-in hybrid (dense + sparse, server-side RRF)
# ----------------------------------------------------------------------------
def bonus_qdrant():
    from qdrant_client import QdrantClient, models

    print("\n" + "=" * 92)
    print("BONUS - Qdrant native hybrid (dense + sparse, RRF fusion)")
    print("=" * 92)

    vocab = {}

    def sparse_vec(text: str, grow: bool):
        counts = {}
        for tok in tokenize(text):
            if tok not in vocab:
                if not grow:
                    continue
                vocab[tok] = len(vocab)
            counts[vocab[tok]] = counts.get(vocab[tok], 0) + 1
        idx = sorted(counts)
        # tf * idf-style weight using rank_bm25's idf table
        id2tok = {v: k for k, v in vocab.items()}
        vals = [counts[i] * max(bm25.idf.get(id2tok[i], 0.1), 0.1) for i in idx]
        return models.SparseVector(indices=idx, values=vals)

    client = QdrantClient(":memory:")
    client.create_collection(
        "hybrid_demo",
        vectors_config={"dense": models.VectorParams(size=chunk_emb.shape[1], distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    client.upsert(
        "hybrid_demo",
        points=[
            models.PointStruct(
                id=c["id"],
                vector={"dense": chunk_emb[i].tolist(), "sparse": sparse_vec(c["text"], grow=True)},
                payload={"source": c["source"]},
            )
            for i, c in enumerate(chunks)
        ],
    )

    def qdrant_hybrid(query: str):
        q_dense = model.encode([query], normalize_embeddings=True)[0].tolist()
        res = client.query_points(
            "hybrid_demo",
            prefetch=[
                models.Prefetch(query=q_dense, using="dense", limit=CANDIDATES),
                models.Prefetch(query=sparse_vec(query, grow=False), using="sparse", limit=CANDIDATES),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=CANDIDATES,
        )
        return [p.id for p in res.points]

    q_hit = hit_rate(qdrant_hybrid)
    m_hit = hit_rate(lambda q: hybrid_rank(q, 0.5))
    print(f"Hit@3: Qdrant native hybrid {q_hit:.2f} | My manual RRF hybrid {m_hit:.2f}")
    print("Qdrant fuses inside the database (one call, less code); manual RRF lets you set weights.")


if __name__ == "__main__":
    task1()
    task2()
    try:
        bonus_qdrant()
    except Exception as e:          # keep Tasks 1-2 output even if bonus fails
        print(f"\nBonus skipped: {e}")
