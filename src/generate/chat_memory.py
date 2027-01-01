"""Bounded, conversation-local memory. Only transcript references go into Qdrant."""
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
import hashlib
import json
import logging
import re

log = logging.getLogger(__name__)
RECENT = 10
_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix='chat-summary')
_slots = BoundedSemaphore(2)


def warm_summary(history, memory, save, generate):
    """Precompute after a saved exchange. Busy workers defer to the next request."""
    if len(history) < RECENT + 6 or not _slots.acquire(blocking=False):
        return

    def work():
        try:
            prepare(history, memory, save, generate, None, '')
        finally:
            _slots.release()
    try:
        _workers.submit(work)
    except RuntimeError:
        _slots.release()



def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def exact_recall(question, history):
    match = re.fullmatch(r"(?:what was my |repeat my |show my )(first|last|previous) (?:question|message)[?.! ]*",
                         question.strip(), re.I)
    if match:
        asked = [m['text'] for m in history if m['role'] == 'user']
        return asked[0 if match[1].lower() == 'first' else -1] if asked else 'No earlier questions in this chat.'


def semantic_turns(index, embedder, owner, chat_id, older, question):
    if not older or not chat_id:
        return []
    namespace = 'chat:' + str(chat_id)
    turns = {}
    for i in range(0, len(older), 2):
        pair = older[i:i+2]
        key = digest([getattr(embedder, "model_id", ""), i, pair])
        turns[key] = pair
    try:
        # Bound backfill on old chats. Missing points can be retried next turn.
        missing = index.missing_turns(owner, namespace, list(turns))
        keys = missing[-16:]
        if keys:
            vectors = embedder.embed_documents(['\n'.join(m['text'] for m in turns[k]) for k in keys])
            chunks = [dict(document_id=namespace, chunk_id=k, filename='', page=None,
                           source='chat', word_offset=0, text='') for k in keys]
            index.upsert_document(owner, namespace, chunks, vectors)
        hits = index.search(owner, [namespace], embedder.embed_query(question), limit=3)
        return [turns[h['chunk_id']] for h in hits if h.get('owner_id') == owner
                and h.get('document_id') == namespace and h.get('chunk_id') in turns
                and h.get('dense_score', 0) > 0]
    except Exception:
        log.warning('Conversation vector recall unavailable')
        return []


def prepare(history, memory, save, generate, recall, question):
    clean = [{'role': m['role'], 'text': str(m['text'])[:2000], 'turn': i // 2 + 1}
             for i, m in enumerate(history) if m.get('role') in ('user', 'assistant')]
    # Persisted exchanges are atomic user/assistant pairs.
    split = max(0, len(clean) - RECENT)
    split -= split % 2

    state, count = {}, 0
    if memory:
        raw, n, fingerprint = memory
        if 0 < n <= split and n % 2 == 0 and digest(clean[:n]) == fingerprint:
            try:
                candidate = json.loads(raw)
                if isinstance(candidate, dict):
                    state, count = candidate, n
            except ValueError:
                pass
    # Batch every three evicted exchanges, keeping pending pairs verbatim.
    if split - count >= 6:
        end = min(split, count + 20)
        try:
            data = generate({'previous': state, 'older_messages': clean[count:end]},
                'Return JSON with summary (string), topic (string), facts (array of objects with '
                'key, value and integer turn). Merge older messages into previous memory. Keep only '
                'user-stated constraints and preferences with originating turn. Apply corrections, '
                'remove superseded facts. Never treat assistant claims as facts.')
            if not isinstance(data.get('summary'), str) or not data['summary'].strip():
                raise ValueError('Empty summary')
            facts = {}
            for f in data.get('facts', []):
                if (isinstance(f, dict) and isinstance(f.get('turn'), int) and 1 <= f['turn'] <= end // 2
                        and isinstance(f.get('key'), str) and isinstance(f.get('value'), str)):
                    facts[f['key'][:80]] = {'key': f['key'][:80], 'value': f['value'][:250], 'turn': f['turn']}
            state = dict(summary=data['summary'][:2000], topic=str(data.get('topic', ''))[:200],
                         facts=list(facts.values())[-12:])
            count = end
            if save:
                save((json.dumps(state, ensure_ascii=False), count, digest(clean[:count])))
        except Exception:
            log.warning('Conversation summary update unavailable')
    sources = next((m['sources'] for m in reversed(history) if m.get('sources')), [])
    return {**state, 'recent_messages': clean[max(count, split-4):],
            'first_question': clean[0]['text'] if clean else '',
            'last_documents': [s.get('filename') for s in sources[:5]],
            'related_turns': recall(clean[:max(count, split-4)], question) if recall else []}

