"""Local hybrid BM25 and dense search over the generic document library."""
from collections import Counter
import math
import re

from src.ingest.library import _validate_vector


def tokenize(text):
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def hybrid_search(library, owner, query, *, k=5, candidates=50):
    if not query.strip() or k < 1 or candidates < 1:
        raise ValueError("A nonempty query and positive result limits are required")
    chunks = library.chunks(owner)
    if not chunks:
        return []
    qvec = _validate_vector(library.embedder.embed_query(query))
    if any(len(c['vector']) != len(qvec) for c in chunks):
        raise ValueError("Query embedding dimensions do not match stored vectors")
    docs = [tokenize(c['text']) for c in chunks]
    query_tokens = set(tokenize(query))
    avg_length = sum(map(len, docs)) / len(docs) or 1
    frequencies = Counter(token for doc in docs for token in set(doc))
    keyword = []
    dense = []
    qnorm = math.sqrt(sum(x*x for x in qvec))
    for chunk, tokens in zip(chunks, docs):
        counts = Counter(tokens)
        score = sum(math.log(1 + (len(docs) - frequencies[t] + 0.5) / (frequencies[t] + 0.5)) *
                    counts[t] * 2.2 / (counts[t] + 1.2 * (0.25 + 0.75 * len(tokens) / avg_length))
                    for t in query_tokens if counts[t])
        if score > 0:
            keyword.append((score, chunk))
        vector = chunk['vector']
        cosine = sum(a*b for a, b in zip(qvec, vector)) / (qnorm * math.sqrt(sum(x*x for x in vector)))
        dense.append((cosine, chunk))
    # Exclude non-positive similarities; they provide no evidence of semantic relevance.
    dense = [(score, chunk) for score, chunk in dense if score > 0]
    ranks = {}
    for results in (keyword, dense):
        for rank, (_, chunk) in enumerate(sorted(results, key=lambda item: (-item[0], item[1]['chunk_id']))[:candidates], 1):
            key = chunk['chunk_id']
            if key not in ranks:
                ranks[key] = [chunk, 0.0]
            ranks[key][1] += 1 / (60 + rank)
    ordered = sorted(ranks.values(), key=lambda item: (-item[1], item[0]['chunk_id']))[:k]
    return [{**{key: value for key, value in chunk.items() if key != 'vector'}, 'score': score}
            for chunk, score in ordered]


class SentenceTransformerEmbedder:
    """Local model adapter. Model loading can download weights; use only in isolated development."""
    def __init__(self, model_name='intfloat/multilingual-e5-small', *, local_files_only=True):
        from sentence_transformers import SentenceTransformer
        if 'e5' not in model_name.lower():
            raise ValueError('This adapter requires an E5 embedding model')
        self.model_id = model_name
        self.model = SentenceTransformer(model_name, local_files_only=local_files_only)

    def embed_documents(self, texts):
        return self.model.encode(['passage: ' + text for text in texts]).tolist()

    def embed_query(self, text):
        return self.model.encode('query: ' + text).tolist()
