"""Qdrant dense index; client and collection are explicitly supplied by the caller.

Owner IDs and authorized document IDs MUST come from server-side authentication and
metadata authorization. This adapter alone is not an authorization boundary.
"""
import uuid

from qdrant_client import models

from src.ingest.library import _validate_vector


class QdrantStore:
    def __init__(self, client, collection, *, dimensions=768):
        if not collection or dimensions < 1:
            raise ValueError('Collection and embedding dimensions are required')
        self.client, self.collection, self.dimensions = client, collection, dimensions

    def create_collection(self):
        """Explicit provisioning step; caller must verify the target is non-production."""
        self.client.create_collection(collection_name=self.collection,
            vectors_config=models.VectorParams(size=self.dimensions, distance=models.Distance.COSINE))
        for field in ('owner_id', 'document_id'):
            self.client.create_payload_index(collection_name=self.collection, field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD, wait=True)

    def upsert_document(self, owner, document_id, chunks, vectors):
        if not owner or not document_id or not chunks or len(chunks) != len(vectors):
            raise ValueError('Owner, document, chunks and matching vectors are required')
        points = []
        seen = set()
        for chunk, vector in zip(chunks, vectors):
            vector = _validate_vector(vector)
            if len(vector) != self.dimensions or chunk.get('document_id') != document_id:
                raise ValueError('Chunk document or vector dimensions do not match')
            chunk_id = chunk['chunk_id']
            if chunk_id in seen:
                raise ValueError('Duplicate chunk ID')
            seen.add(chunk_id)
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f'{owner}\0{document_id}\0{chunk_id}'))
            payload = {key: chunk[key] for key in ('chunk_id', 'document_id', 'filename', 'page', 'source', 'word_offset', 'text')}
            payload['owner_id'] = owner
            points.append(models.PointStruct(id=point_id, vector=vector, payload=payload))
        self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def search(self, owner, document_ids, vector, *, limit=50):
        if not owner or limit < 1:
            raise ValueError('Owner and positive limit are required')
        if not document_ids:
            return []
        vector = _validate_vector(vector)
        if len(vector) != self.dimensions:
            raise ValueError('Query vector dimensions do not match collection')
        result = self.client.query_points(collection_name=self.collection, query=vector,
            query_filter=models.Filter(must=[
                models.FieldCondition(key='owner_id', match=models.MatchValue(value=owner)),
                models.FieldCondition(key='document_id', match=models.MatchAny(any=list(document_ids))),
            ]), limit=limit, with_payload=True)
        return [{**point.payload, 'dense_score': point.score} for point in result.points]

    def delete_document(self, owner, document_id):
        if not owner or not document_id:
            raise ValueError('Owner and document ID are required')
        self.client.delete(collection_name=self.collection, points_selector=models.FilterSelector(
            filter=models.Filter(must=[
                models.FieldCondition(key='owner_id', match=models.MatchValue(value=owner)),
                models.FieldCondition(key='document_id', match=models.MatchValue(value=document_id)),
            ])), wait=True)

    def missing_turns(self, owner, namespace, keys):
        if not owner or not namespace.startswith('chat:'):
            raise ValueError('Invalid chat scope')
        missing = []
        for start in range(0, len(keys), 128):
            ids = {str(uuid.uuid5(uuid.NAMESPACE_URL, f'{owner}\0{namespace}\0{k}')): k
                   for k in keys[start:start+128]}
            found = self.client.retrieve(collection_name=self.collection, ids=list(ids),
                                         with_payload=False, with_vectors=False)
            for point in found:
                ids.pop(str(point.id), None)
            missing.extend(ids.values())
        return missing
