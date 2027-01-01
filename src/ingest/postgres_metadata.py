"""Server-side metadata repository for the isolated rag_development schema.

The database connection must be trusted and protected. Callers must authenticate
the owner independently; this repository alone is not an access-control boundary.
Schema creation is intentionally separate and never automatic.
"""
import json


class PostgresMetadata:
    def __init__(self, connect, *, limit=3):
        self.connect = connect
        self.limit = limit

    def reserve(self, owner, document_id, filename):
        if not owner or not document_id or not filename:
            raise ValueError('Owner, document ID and filename are required')
        with self.connect() as db:
            with db.cursor() as cur:
                # Serialize count-and-insert for a given owner across processes.
                cur.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))', (owner,))
                cur.execute('SELECT count(*) FROM rag_development.documents WHERE owner_id=%s', (owner,))
                if cur.fetchone()[0] >= self.limit:
                    raise ValueError('Document limit reached')
                cur.execute('INSERT INTO rag_development.documents (id, owner_id, filename, status) VALUES (%s,%s,%s,%s)',
                            (document_id, owner, filename, 'processing'))

    def mark_ready(self, owner, document_id, chunks):
        if not chunks or any(c.get('document_id') != document_id for c in chunks):
            raise ValueError('Chunks must belong to the document')
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute("UPDATE rag_development.documents SET status='ready' WHERE id=%s AND owner_id=%s AND status='processing'",
                            (document_id, owner))
                if cur.rowcount != 1:
                    raise ValueError('Document not processing or owner mismatch')
                cur.executemany('INSERT INTO rag_development.chunks (id, document_id, data) VALUES (%s,%s,%s::jsonb)',
                                [(c['chunk_id'], document_id, json.dumps(c)) for c in chunks])

    def mark_failed(self, owner, document_id):
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute("UPDATE rag_development.documents SET status='failed' WHERE id=%s AND owner_id=%s AND status='processing'",
                            (document_id, owner))

    def mark_deleting(self, owner, document_id):
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute("UPDATE rag_development.documents SET status='deleting' WHERE id=%s AND owner_id=%s AND status IN ('ready', 'failed', 'deleting')",
                            (document_id, owner))
                return cur.rowcount == 1

    def consume_quota(self, owner, kind, *, user_limit, global_limit):
        if not owner or kind not in ('upload', 'question') or min(user_limit, global_limit) < 1:
            raise ValueError('Invalid quota request')
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))', ('rag-usage:' + kind,))
                cur.execute("SELECT owner_id, count FROM rag_development.daily_usage WHERE day=(now() AT TIME ZONE 'UTC')::date AND kind=%s AND owner_id IN (%s, %s)", (kind, owner, '__global__'))
                counts = dict(cur.fetchall())
                if counts.get(owner, 0) >= user_limit or counts.get('__global__', 0) >= global_limit:
                    raise ValueError('Daily usage limit reached')
                for key in (owner, '__global__'):
                    cur.execute("""INSERT INTO rag_development.daily_usage (day, owner_id, kind, count)
                        VALUES ((now() AT TIME ZONE 'UTC')::date, %s, %s, 1)
                        ON CONFLICT (day, owner_id, kind) DO UPDATE SET count=rag_development.daily_usage.count + 1""", (key, kind))

    def finish_delete(self, owner, document_id):
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute("DELETE FROM rag_development.documents WHERE id=%s AND owner_id=%s AND status='deleting'",
                            (document_id, owner))

    def list_documents(self, owner):
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute('SELECT id, filename, status, created_at FROM rag_development.documents WHERE owner_id=%s ORDER BY created_at', (owner,))
                return [{'id': str(row[0]), 'filename': row[1], 'status': row[2], 'created_at': row[3]} for row in cur.fetchall()]

    def ready_chunks(self, owner):
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute("""SELECT c.data FROM rag_development.chunks c
                    JOIN rag_development.documents d ON d.id=c.document_id
                    WHERE d.owner_id=%s AND d.status='ready'""", (owner,))
                return [row[0] for row in cur.fetchall()]

    def conversations(self, owner):
        with self.connect() as db, db.cursor() as cur:
            cur.execute('SELECT id, title FROM rag_development.conversations WHERE owner_id=%s ORDER BY updated_at DESC, id', (owner,))
            return [{'id': str(row[0]), 'title': row[1]} for row in cur.fetchall()]

    def conversation_messages(self, owner, conversation_id):
        with self.connect() as db, db.cursor() as cur:
            cur.execute('SELECT 1 FROM rag_development.conversations WHERE id=%s AND owner_id=%s', (conversation_id, owner))
            if not cur.fetchone():
                raise ValueError('Conversation not found')
            cur.execute('SELECT role, body, sources FROM rag_development.messages WHERE conversation_id=%s ORDER BY sequence', (conversation_id,))
            return [{'role': role, 'text': body, 'sources': sources} for role, body, sources in cur.fetchall()]

    def conversation_summary(self, owner, conversation_id):
        with self.connect() as db, db.cursor() as cur:
            cur.execute('SELECT summary, summary_message_count, summary_fingerprint FROM rag_development.conversations WHERE id=%s AND owner_id=%s', (conversation_id, owner))
            row = cur.fetchone()
            if not row:
                raise ValueError('Conversation not found')
            return tuple(row)

    def save_conversation_summary(self, owner, conversation_id, memory, *, expected_fingerprint):
        summary, count, fingerprint = memory
        with self.connect() as db, db.cursor() as cur:
            cur.execute('UPDATE rag_development.conversations SET summary=%s, summary_message_count=%s, summary_fingerprint=%s WHERE id=%s AND owner_id=%s AND summary_fingerprint = %s',
                        (summary, count, fingerprint, conversation_id, owner, expected_fingerprint))

    def save_exchange(self, owner, conversation_id, question, answer):
        # Keep references only: deleted document passages must not survive in
        # the message's source snapshot. The generated answer remains in history.
        source_keys = ('number', 'document_id', 'chunk_id', 'filename', 'page')
        sources = [{key: source.get(key) for key in source_keys} for source in answer['sources']]
        with self.connect() as db, db.cursor() as cur:
            cur.execute('SELECT id FROM rag_development.conversations WHERE id=%s AND owner_id=%s FOR UPDATE', (conversation_id, owner))
            if not cur.fetchone():
                raise ValueError('Conversation not found')
            cur.executemany('INSERT INTO rag_development.messages (conversation_id, role, body, sources) VALUES (%s,%s,%s,%s::jsonb)', [
                (conversation_id, 'user', question, '[]'),
                (conversation_id, 'assistant', answer['answer'], json.dumps(sources))])
            cur.execute('UPDATE rag_development.conversations SET updated_at=now() WHERE id=%s AND owner_id=%s', (conversation_id, owner))

    def new_conversation(self, owner, conversation_id, title):
        with self.connect() as db, db.cursor() as cur:
            cur.execute('INSERT INTO rag_development.conversations (id, owner_id, title) VALUES (%s,%s,%s)', (conversation_id, owner, title[:80]))
