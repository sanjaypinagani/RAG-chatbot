"""Verify identity at every operation; provider clients remain server-side."""
import re
import uuid

from src.generate.chat_memory import exact_recall, semantic_turns, warm_summary
from src.retrieve.cloud_hybrid import cloud_hybrid_search


def retrieval_question(question, history):
    """Best-effort fallback when the query model is unavailable."""
    words = re.findall(r"[\w']+", question.lower())
    references = {'it', 'its', 'this', 'that', 'these', 'those', 'they', 'them', 'their', 'again', 'more', 'above', 'previous'}
    implicit = re.match(r'^(who qualifies|and |deadline|how much|when |ఎవరు|ఎప్పుడు)', question.strip(), re.I)
    if len(words) > 12 or not (implicit or set(words) & references):
        return question
    previous_answer = next((str(m.get('text', '')).strip() for m in reversed(history)
                            if m.get('role') == 'assistant' and m.get('sources') and str(m.get('text', '')).strip()), '')
    if previous_answer:
        return f'{previous_answer[:1000]}\n{question}'
    previous = next((str(m.get('text', '')).strip() for m in reversed(history)
                     if m.get('role') == 'user'
                     and len(re.findall(r"[\w']+", str(m.get('text', '')))) >= 2
                     and not (set(re.findall(r"[\w']+", str(m.get('text', '')).lower())) & {'again', 'more', 'previous', 'above'})), '')
    return f'{previous[:500]}\n{question}' if previous else question


class CloudRAG:
    def __init__(self, auth, metadata, ingestion, index, embedder, answerer):
        self.auth, self.metadata, self.ingestion = auth, metadata, ingestion
        self.index, self.embedder, self.answerer = index, embedder, answerer

    def documents(self, token):
        return self.metadata.list_documents(self.auth.verify(token))

    def conversations(self, token):
        return self.metadata.conversations(self.auth.verify(token))

    def messages(self, token, conversation_id):
        owner = self.auth.verify(token)
        messages = self.metadata.conversation_messages(owner, conversation_id)
        chunks = {c['chunk_id']: c for c in self.metadata.ready_chunks(owner)}
        for message in messages:
            for source in message['sources']:
                chunk = chunks.get(source['chunk_id'])
                if chunk and chunk['document_id'] == source['document_id']:
                    source['text'] = chunk['text']
                else:
                    source['text'] = 'This source is no longer available.'
        return messages

    def chat(self, token, question, conversation_id=None):
        owner = self.auth.verify(token)
        history = self.metadata.conversation_messages(owner, conversation_id) if conversation_id else []
        memory = self.metadata.conversation_summary(owner, conversation_id) if history else None
        def save_memory(value):
            nonlocal memory
            self.metadata.save_conversation_summary(owner, conversation_id, value,
                                                    expected_fingerprint=memory[2] if memory else '')
            memory = value

        result = self.ask(token, question, history=history, memory=memory, save_memory=save_memory,
                          conversation_id=conversation_id)
        if not conversation_id:
            conversation_id = str(uuid.uuid4())
            self.metadata.new_conversation(owner, conversation_id, question.strip())
        self.metadata.save_exchange(owner, conversation_id, question, result)
        if history and result.get('sources') and len(history) + 2 >= 16:
            updated = history + [dict(role='user', text=question), dict(role='assistant', text=result['answer'])]
            warm_summary(updated, memory, save_memory, self.answerer._json)
        return conversation_id

    def add(self, token, filename, data):
        owner = self.auth.verify(token)
        self.metadata.consume_quota(owner, 'upload', user_limit=10, global_limit=50)
        return self.ingestion.add(owner, filename, data)

    def delete(self, token, document_id):
        return self.ingestion.delete(self.auth.verify(token), document_id)

    def ask(self, token, question, search_question=None, history=None, memory=None, save_memory=None,
            conversation_id=None):
        if not question.strip() or len(question) > 2000:
            raise ValueError('Question must contain 1 to 2000 characters')
        owner = self.auth.verify(token)
        if re.fullmatch(r'\s*(?:hi|hello|hey|good morning|good afternoon|good evening)[!.\s]*', question, re.IGNORECASE):
            return {'answer': 'Hello! Ask me a question about your documents.', 'sources': []}
        history = history or []
        recalled = exact_recall(question, history)
        if recalled is not None:
            return {'answer': recalled, 'sources': []}
        context = None
        if history:
            self.metadata.consume_quota(owner, 'question', user_limit=30, global_limit=300)

            def recall(older, query):
                return semantic_turns(self.index, self.embedder, owner, conversation_id, older, query)

            search_question, context = self.answerer.conversation_context(
                history, question, memory=memory, save_memory=save_memory, recall=recall)
            if 'direct_reply' in context:
                return {'answer': context['direct_reply'], 'sources': []}
            search_question = search_question or retrieval_question(question, history)
            context['resolved_question'] = search_question
        chunks = self.metadata.ready_chunks(owner)
        if not chunks:
            return self.answerer.answer(question, [])
        if not history:
            self.metadata.consume_quota(owner, 'question', user_limit=30, global_limit=300)
        passages = cloud_hybrid_search(self.index, self.embedder, owner, chunks, search_question or question, k=5)
        if context is not None:
            return self.answerer.answer(question, passages, context=context)
        return self.answerer.answer(search_question or question, passages)
