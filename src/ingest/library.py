"""Local-only document library for development; not an authentication boundary."""
import json
import math
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from src.ingest.general import extract_document, make_chunks


class DocumentLibrary:
    """Store originals, chunks and embeddings together in one SQLite transaction.

    The caller must supply a trusted owner ID. This local implementation is not
    suitable for untrusted multi-user deployments; it does not authenticate users.
    """

    def __init__(self, path, embedder, *, limit=3):
        self.path = Path(path)
        self.embedder = embedder
        self.limit = limit
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, filename TEXT NOT NULL,
                    original BLOB NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    page INTEGER, source TEXT NOT NULL, word_offset INTEGER NOT NULL,
                    text TEXT NOT NULL, vector TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS documents_owner ON documents(owner);
                CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)
            existing = db.execute("SELECT value FROM settings WHERE key='embedding_model'").fetchone()
            if existing and existing[0] != self.embedder.model_id:
                raise ValueError("Embedding model differs from the existing library; rebuild it first.")
            db.execute("INSERT OR IGNORE INTO settings VALUES ('embedding_model', ?)", (self.embedder.model_id,))

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, owner, filename, data, *, ocr=None):
        if not owner or not filename:
            raise ValueError("owner and filename are required")
        pages = extract_document(filename, data, ocr=ocr)
        document_id = str(uuid.uuid4())
        chunks = make_chunks(document_id, filename, pages)
        if not chunks:
            raise ValueError("Document contains no searchable text")
        vectors = self.embedder.embed_documents([chunk['text'] for chunk in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("Embedding count does not match chunks")
        vectors = [_validate_vector(vector) for vector in vectors]
        if len({len(vector) for vector in vectors}) != 1:
            raise ValueError("Embedding dimensions are inconsistent")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COUNT(*) FROM documents WHERE owner=?", (owner,)).fetchone()[0] >= self.limit:
                raise ValueError(f"Document limit of {self.limit} reached")
            dimension = db.execute("SELECT value FROM settings WHERE key='dimensions'").fetchone()
            if dimension and int(dimension[0]) != len(vectors[0]):
                raise ValueError("Embedding dimensions differ from the existing library")
            db.execute("INSERT OR IGNORE INTO settings VALUES ('dimensions', ?)", (str(len(vectors[0])),))
            db.execute("INSERT INTO documents (id, owner, filename, original) VALUES (?, ?, ?, ?)",
                       (document_id, owner, filename, data))
            db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)", [
                (c['chunk_id'], document_id, c['page'], c['source'], c['word_offset'], c['text'], json.dumps(v))
                for c, v in zip(chunks, vectors)])
        return document_id

    def list_documents(self, owner):
        if not owner:
            raise ValueError("owner is required")
        with self._connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT id, filename, created_at FROM documents WHERE owner=? ORDER BY created_at, id", (owner,))]

    def delete(self, owner, document_id):
        if not owner:
            raise ValueError("owner is required")
        with self._connect() as db:
            return db.execute("DELETE FROM documents WHERE id=? AND owner=?", (document_id, owner)).rowcount == 1

    def chunks(self, owner):
        if not owner:
            raise ValueError("owner is required")
        with self._connect() as db:
            rows = db.execute("""SELECT c.id AS chunk_id, c.document_id, d.filename, c.page,
                c.source, c.word_offset, c.text, c.vector FROM chunks c
                JOIN documents d ON d.id=c.document_id WHERE d.owner=?""", (owner,)).fetchall()
        return [{**dict(row), 'vector': json.loads(row['vector'])} for row in rows]


def _validate_vector(vector):
    try:
        result = [float(x) for x in vector]
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid embedding") from exc
    if not result or not all(math.isfinite(x) for x in result) or not any(result):
        raise ValueError("Embedding must be finite and nonzero")
    return result
