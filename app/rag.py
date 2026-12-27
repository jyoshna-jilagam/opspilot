"""Hybrid retrieval: BM25 + dense vectors in FAISS, fused with Reciprocal Rank Fusion, with abstention.
Dense backend: LSA (TF-IDF + SVD, offline, default) or MiniLM via fastembed (OPSPILOT_EMBEDDINGS=minilm).
Falls back to exact numpy search when faiss is not installed."""
import json, logging, math, os, re
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
log = logging.getLogger(__name__)

STOP = set(ENGLISH_STOP_WORDS) | {"does", "say", "says", "did", "policy", "rule", "rules", "law", "document", "documents", "under", "india", "indian", "according", "act", "nist", "framework"}
AI_Q = re.compile(r"\b(nist|ai|a\.i\.|si rmf|super intelligence|artificial intelligence|trustworth\w*|govern function|model risk|risk management framework)\b", re.I)

def tokens(s):
    out = []
    for w in re.findall(r"[a-z0-9]+", s.lower()):
        if w in STOP: continue
        for suf in ("ing", "ies", "ed", "es", "s"):   # very light stemming
            if w.endswith(suf) and len(w) - len(suf) >= 4: w = w[:-len(suf)] + ("y" if suf == "ies" else ""); break
        out.append(w)
    return out

def chunk_documents(docs_dir):
    """Existing TXT sample policies (one chunk per numbered rule). These are SIMULATED, not law."""
    chunks = []
    for f in sorted(Path(docs_dir).glob("*.txt")):
        lines = [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        for i, l in enumerate(lines[1:], 1):
            chunks.append({"source": f.name, "title": lines[0] + " (simulated)", "kind": "sample_policy", "jurisdiction": "simulated",
                           "page": None, "chunk_id": i, "text": re.sub(r"^\d+\.\s*", "", l)})
    return chunks

class PolicyIndex:
    def __init__(self, docs_dir, knowledge_file=None):
        self.chunks = chunk_documents(docs_dir); self.backend = "none"
        if knowledge_file and Path(knowledge_file).exists():
            self.chunks += json.loads(Path(knowledge_file).read_text(encoding="utf-8"))
        if not self.chunks: return
        texts = [c["text"] for c in self.chunks]
        self.tf = [Counter(tokens(t)) for t in texts]
        self.len = np.array([sum(c.values()) for c in self.tf], float)
        df = Counter(w for c in self.tf for w in c); n = len(texts)
        self.idf = {w: math.log(1 + (n - d + .5) / (d + .5)) for w, d in df.items()}
        self.model, dense = None, "lsa"
        if os.getenv("OPSPILOT_EMBEDDINGS") == "minilm":
            try:
                from fastembed import TextEmbedding
                self.model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2"); emb = self._norm(np.array(list(self.model.embed(texts)))); dense = "minilm"
            except Exception as e:
                log.warning("MiniLM unavailable (%s); using LSA", type(e).__name__); self.model = None
        if self.model is None:
            self.vec = TfidfVectorizer(tokenizer=tokens, token_pattern=None, sublinear_tf=True)
            m = self.vec.fit_transform(texts)
            self.svd = TruncatedSVD(max(1, min(128, m.shape[0] - 1, m.shape[1] - 1)), random_state=42)
            emb = self._norm(self.svd.fit_transform(m))
        try:
            import faiss
            self.index = faiss.IndexFlatIP(emb.shape[1]); self.index.add(emb); ann = "faiss"
        except ImportError:
            self.index, self.emb, ann = None, emb, "numpy"
        self.backend = f"bm25+{dense}-{ann}"

    @staticmethod
    def _norm(a):
        return (a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)).astype("float32")

    def _dense(self, query):
        v = self._norm(np.array(list(self.model.embed([query])))) if self.model else self._norm(self.svd.transform(self.vec.transform([query])))
        if self.index is None: return list(np.argsort(-(self.emb @ v[0]))[:20])
        return list(self.index.search(v, min(20, len(self.chunks)))[1][0])

    def _bm25(self, q):
        avg = self.len.mean(); s = np.zeros(len(self.chunks))
        for w in set(q):
            f = np.array([c.get(w, 0) for c in self.tf], float)
            s += self.idf.get(w, 0) * f * 2.5 / (f + 1.5 * (.25 + .75 * self.len / avg))
        return s

    def search(self, query, k=4, min_coverage=0.6):
        """Returns [] (abstain) when no retrieved chunk contains enough of the query's informative terms."""
        q = tokens(query)
        if not self.chunks or not q: return []
        ai = bool(AI_Q.search(query))
        allowed = [(c["kind"] == "ai_governance") == ai for c in self.chunks]   # NIST only for AI-risk questions
        if ai: q = [w for w in q if w not in ("ai", "artificial")] + ["si"]     # the draft says "SI", not "AI"
        bm = self._bm25(q)
        ranks = [[i for i in np.argsort(-bm) if bm[i] > 0 and allowed[i]][:20], [i for i in self._dense(" ".join(q)) if allowed[i]]]
        fused = Counter()
        for r in ranks:
            for pos, i in enumerate(r): fused[int(i)] += 1 / (60 + pos)
        unseen = math.log(1 + len(self.chunks))
        total = sum(self.idf.get(w, unseen) for w in set(q))
        cover = lambda i: sum(self.idf.get(w, unseen) for w in set(q) if w in self.tf[i]) / total
        hits = [(i, s, cover(i)) for i, s in fused.most_common(12)]
        if not hits or max(h[2] for h in hits) < min_coverage: return []
        out = []
        for i, s, cv in hits[:k]:
            if cv >= min_coverage * .5:
                out.append({**self.chunks[i], "score": round(s, 4), "coverage": round(cv, 2)})
        return out

def cite(c):
    if c.get("page") is None: return f"[{c['source']} #{c['chunk_id']}, simulated policy]"
    extra = f" / printed {c['printed_page']}" if c.get("printed_page") != c["page"] else ""
    return f"[{c['title']}, PDF p.{c['page']}{extra}]"
