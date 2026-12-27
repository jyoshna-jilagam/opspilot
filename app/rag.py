"""Policy retrieval. Chunk -> embed -> index -> top-k. Uses SentenceTransformers+FAISS if installed/available, else TF-IDF cosine (no downloads)."""
import logging, re
from pathlib import Path
log = logging.getLogger(__name__)

def chunk_documents(docs_dir):
    chunks = []
    for f in sorted(Path(docs_dir).glob("*.txt")):
        lines = [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        for i, l in enumerate(lines[1:], 1):  # line 0 = title; each numbered rule = one chunk
            chunks.append({"source": f.name, "chunk_id": i, "text": re.sub(r"^\d+\.\s*", "", l)})
    return chunks

class PolicyIndex:
    def __init__(self, docs_dir):
        self.chunks = chunk_documents(docs_dir); self.backend = "none"
        if not self.chunks: return
        texts = [c["text"] for c in self.chunks]
        try:
            import faiss, numpy as np
            from sentence_transformers import SentenceTransformer
            self.st = SentenceTransformer("all-MiniLM-L6-v2")
            emb = self.st.encode(texts, normalize_embeddings=True).astype("float32")
            self.index = faiss.IndexFlatIP(emb.shape[1]); self.index.add(emb); self.backend = "sentence-transformers+faiss"
        except Exception as e:
            log.info("Embedding backend unavailable (%s); using TF-IDF", type(e).__name__)
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit(texts); self.mat = self.vec.transform(texts); self.backend = "tfidf"

    def search(self, query, k=3, min_score=0.05):
        if not self.chunks: return []
        if self.backend == "tfidf":
            sc = (self.mat @ self.vec.transform([query]).T).toarray().ravel()
            order = sc.argsort()[::-1][:k]
        else:
            import numpy as np
            s, i = self.index.search(self.st.encode([query], normalize_embeddings=True).astype("float32"), k)
            order, sc = i[0], {j: v for j, v in zip(i[0], s[0])}
        return [{**self.chunks[j], "score": round(float(sc[j]), 3)} for j in order if sc[j] >= min_score]
