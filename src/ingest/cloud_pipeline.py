"""Provider-neutral ingestion workflow for an isolated cloud document library.

The metadata and file stores must enforce access using a verified user identity.
The caller supplies an authenticated owner; this service does not authenticate.
"""
import uuid
from threading import BoundedSemaphore

from src.ingest.general import extract_document, make_chunks
from src.api.errors import DocumentProcessingError

_PROCESSING_SLOT = BoundedSemaphore(1)


class CloudIngestion:
    def __init__(self, metadata, files, index, embedder):
        self.metadata, self.files, self.index, self.embedder = metadata, files, index, embedder

    def add(self, owner, filename, data, *, ocr=None):
        if not owner or not filename:
            raise ValueError('A verified owner and filename are required')
        if not _PROCESSING_SLOT.acquire(blocking=False):
            raise RuntimeError('Another document is being processed; try again shortly')
        try:
            return self._add(owner, filename, data, ocr=ocr)
        finally:
            _PROCESSING_SLOT.release()

    def _add(self, owner, filename, data, *, ocr=None):
        pages = extract_document(filename, data, ocr=ocr)
        document_id = str(uuid.uuid4())
        chunks = make_chunks(document_id, filename, pages)
        if not chunks:
            raise ValueError('No searchable text found')
        # Metadata must enforce the three-document cap atomically and persist the
        # reservation before any external file or index writes are attempted.
        self.metadata.reserve(owner, document_id, filename)
        stage = 'storage'
        try:
            self.files.put(owner, document_id, filename, data)
            stage = 'embeddings'
            vectors = self.embedder.embed_documents([chunk['text'] for chunk in chunks])
            stage = 'search index'
            self.index.upsert_document(owner, document_id, chunks, vectors)
            stage = 'database'
            self.metadata.mark_ready(owner, document_id, chunks)
        except Exception as exc:
            # Failed reservations remain visible for cleanup and retry. Do not
            # delete or pretend success when an external write may have succeeded.
            try:
                self.metadata.mark_failed(owner, document_id)
            except Exception:
                pass
            raise DocumentProcessingError(f'Could not complete the {stage} step. Please try again; you can remove the failed document in Files.') from exc
        return document_id

    def delete(self, owner, document_id):
        if not owner or not document_id:
            raise ValueError('A verified owner and document ID are required')
        # Marking inaccessible first prevents retrieval even if cleanup fails.
        if not self.metadata.mark_deleting(owner, document_id):
            return False
        self.index.delete_document(owner, document_id)
        self.files.delete(owner, document_id)
        self.metadata.finish_delete(owner, document_id)
        return True
