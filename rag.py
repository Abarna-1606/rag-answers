"""Retrieval-augmented answers over my own documents.

Pipeline: load docs -> chunk -> embed (TF-IDF vectors) -> retrieve top chunks for a question
-> show answer WITH the retrieved passages -> say "not in the documents" if nothing matches.
No API key needed. If ANTHROPIC_API_KEY is set, a model writes the answer from the passages.
"""
import math
import os
import re
from collections import Counter
from pathlib import Path

CHUNK_SIZE = 250      # max characters per chunk
TOP_K = 2             # passages shown with every answer
THRESHOLD = 0.17      # below this similarity we say "not in the documents"
NOT_FOUND = "I could not find this in the documents."

STOPWORDS = set("""a an the is are was were be been of to in on at for from by with and or not no
what which who whom how when where why do does did can could should would will i me my we our you your
it its this that these those as if than then there their they them he she his her has have had into
about any all""".split())


# 1. CHUNKING: split into sentences, group them into chunks of up to CHUNK_SIZE characters,
#    repeating the last sentence of a chunk at the start of the next one (overlap) so
#    that facts at a boundary are not lost.
def chunk_text(text, size=CHUNK_SIZE):
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks, current = [], []
    for s in sentences:
        if current and len(" ".join(current + [s])) > size:
            chunks.append(" ".join(current))
            current = [current[-1]] if len(current[-1]) + len(s) < size else []
        current.append(s)
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_chunks(folder="docs"):
    chunks = []
    for path in sorted(Path(folder).glob("*.txt")):
        text = " ".join(path.read_text(encoding="utf-8").split())
        for i, c in enumerate(chunk_text(text), start=1):
            chunks.append({"source": path.name, "chunk": i, "text": c})
    return chunks


# 2. EMBEDDING: every text becomes a TF-IDF vector (a dict of word -> weight)
def stem(word):
    """Very light stemmer so 'attend' matches 'attendance', 'withdrawing' matches 'withdraws'."""
    for suffix in ("ance", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


class Index:
    def __init__(self, chunks):
        self.chunks = chunks
        docs = [tokenize(c["text"]) for c in chunks]
        n = len(docs)
        df = Counter(w for d in docs for w in set(d))
        self.idf = {w: math.log((1 + n) / (1 + f)) + 1 for w, f in df.items()}
        self.max_idf = max(self.idf.values())
        self.vectors = [self.embed_tokens(d) for d in docs]

    def embed_tokens(self, tokens, is_query=False):
        tf = Counter(tokens)
        vec = {}
        for w, c in tf.items():
            if w in self.idf:
                vec[w] = c * self.idf[w]
            elif is_query:
                # a question word that appears nowhere in the documents is evidence that
                # the answer is not there, so it lowers the similarity score
                vec["?" + w] = c * self.max_idf * 0.5
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {w: v / norm for w, v in vec.items()} if norm else {}

    def embed(self, text):
        return self.embed_tokens(tokenize(text), is_query=True)

    # 3. RETRIEVAL: cosine similarity between the question vector and every chunk vector
    def search(self, question, k=TOP_K):
        q = self.embed(question)
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = sum(w * vec.get(t, 0.0) for t, w in q.items())
            scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:k]


def llm_answer(question, passages):
    """Optional: only used when an API key is set. Model must answer from the passages only."""
    import anthropic

    context = "\n\n".join(f"[{p['source']} #{p['chunk']}] {p['text']}" for _, p in passages)
    prompt = (
        "Answer the question using ONLY the passages below. "
        f'If the passages do not contain the answer, reply exactly: "{NOT_FOUND}"\n\n'
        f"Passages:\n{context}\n\nQuestion: {question}"
    )
    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=os.environ.get("MODEL", "claude-sonnet-5-5"),
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text.strip()


def best_sentence(question, chunk_text_, index):
    """Extractive answer: the sentence of the best chunk that is most similar to the question."""
    q = index.embed(question)
    sentences = re.split(r"(?<=[.!?])\s+", chunk_text_)
    def score(sent):
        v = index.embed_tokens(tokenize(sent))
        return sum(w * v.get(t, 0.0) for t, w in q.items())
    return max(sentences, key=score)


# 4. ANSWER with sources, and an honest "not found" when the match is too weak
def answer(question, index, use_llm=False):
    hits = index.search(question)
    best = hits[0][0] if hits else 0.0
    if best < THRESHOLD:
        return {"answer": NOT_FOUND, "passages": [], "best_score": best}
    passages = [h for h in hits if h[0] >= THRESHOLD]
    if use_llm:
        text = llm_answer(question, passages)
    else:
        text = best_sentence(question, passages[0][1]["text"], index)
    return {"answer": text, "passages": passages, "best_score": best}
