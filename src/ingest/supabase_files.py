"""Server-side private object storage adapter. Never expose its secret to clients."""
import uuid
from urllib.parse import quote, urlsplit


class SupabaseFiles:
    def __init__(self, project_url, secret_key, bucket, *, session=None):
        parsed = urlsplit(project_url)
        if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ('', '/'):
            raise ValueError('An HTTPS Supabase project URL without a path is required')
        if not secret_key or not bucket or '/' in bucket or bucket in ('.', '..'):
            raise ValueError('A server-side key and private bucket are required')
        if session is None:
            import requests
            session = requests.Session()
        self.url = project_url.rstrip('/') + '/storage/v1/object/' + quote(bucket, safe='')
        # New sb_secret_ keys are API keys, not JWT bearer tokens. Legacy
        # service_role keys are JWTs and continue to use the bearer header.
        self.headers = {'apikey': secret_key}
        if not secret_key.startswith('sb_secret_'):
            self.headers['Authorization'] = 'Bearer ' + secret_key
        self.session = session

    @staticmethod
    def _path(owner, document_id):
        # Canonical UUIDs prevent path traversal or ambiguous ownership prefixes.
        try:
            return f'{uuid.UUID(str(owner))}/{uuid.UUID(str(document_id))}/original'
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError('Owner and document IDs must be UUIDs') from exc

    def put(self, owner, document_id, filename, data):
        path = self._path(owner, document_id)
        content_type = 'application/pdf' if filename.lower().endswith('.pdf') else 'text/plain; charset=utf-8'
        response = self.session.post(self.url + '/' + path, data=data,
            headers={**self.headers, 'Content-Type': content_type, 'x-upsert': 'true'}, timeout=60)
        response.raise_for_status()

    def delete(self, owner, document_id):
        response = self.session.delete(self.url, json={'prefixes': [self._path(owner, document_id)]},
            headers=self.headers, timeout=30)
        response.raise_for_status()
