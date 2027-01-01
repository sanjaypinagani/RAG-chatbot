"""Fuse Qdrant dense results with BM25 over pre-authorized, ready chunks."""
from collections import Counter
import math

from src.retrieve.general import tokenize


def cloud_hybrid_search(store, embedder, owner, authorized_chunks, query, *, k=5, candidates=50):
    """Caller must obtain owner and ready chunks from trusted server-side authorization.

    This function never trusts Qdrant payloads as the authorization source. It
    filters both paths to IDs in the supplied authoritative chunk list.
    """
    if not owner or not query.strip() or k < 1 or candidates < 1:
        raise ValueError('Owner, query and positive limits are required')
    chunks = {c['chunk_id']: c for c in authorized_chunks}
    if len(chunks) != len(authorized_chunks):
        raise ValueError('Duplicate authorized chunk IDs')
    if not chunks:
        return []
    doc_ids = sorted({c['document_id'] for c in chunks.values()})
    dense = store.search(owner, doc_ids, embedder.embed_query(query), limit=candidates)
    allowed_dense = []
    for item in dense:
        chunk = chunks.get(item.get('chunk_id'))
        if (chunk and item.get('owner_id') == owner
                and item.get('document_id') == chunk['document_id']
                and item.get('dense_score', 0) > 0):
            allowed_dense.append(chunk)

    tokenized = [(chunk, tokenize(chunk['text'])) for chunk in chunks.values()]
    length = sum(len(tokens) for _, tokens in tokenized) / len(tokenized) or 1
    df = Counter(token for _, tokens in tokenized for token in set(tokens))
    tokens = set(tokenize(query))
    keyword = []
    for chunk, words in tokenized:
        counts = Counter(words)
        score = sum(math.log(1 + (len(tokenized) - df[t] + .5) / (df[t] + .5)) *
                    counts[t] * 2.2 / (counts[t] + 1.2 * (.25 + .75 * len(words) / length))
                    for t in tokens if counts[t])
        if score > 0:
            keyword.append((score, chunk))
    keyword.sort(key=lambda item: (-item[0], item[1]['chunk_id']))
    ranks = {}
    for results in ([chunk for _, chunk in keyword[:candidates]], allowed_dense):
        seen = set()
        for rank, chunk in enumerate(results, 1):
            cid = chunk['chunk_id']
            if cid in seen:
                continue
            seen.add(cid)
            ranks[cid] = ranks.get(cid, 0) + 1 / (60 + rank)
    return [{**chunks[cid], 'score': score} for cid, score in
            sorted(ranks.items(), key=lambda item: (-item[1], item[0]))[:k]]
