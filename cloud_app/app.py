"""Cloud RAG development app. Provision isolated resources before running."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import psycopg
from dotenv import dotenv_values
from qdrant_client import QdrantClient
import streamlit as st

from src.api.cloud_service import CloudRAG
from src.api.supabase_auth import SupabaseAuth
from src.generate.general_answer import GeminiAnswerer
from src.ingest.cloud_pipeline import CloudIngestion
from src.ingest.postgres_metadata import PostgresMetadata
from src.ingest.supabase_files import SupabaseFiles
from src.retrieve.gemini_embeddings import GeminiEmbedder
from src.retrieve.qdrant_store import QdrantStore
from cloud_app.ui import render

st.set_page_config(page_title='Document RAG', layout='wide', initial_sidebar_state='expanded')


def configuration():
    config = dict(dotenv_values('.env'))
    config.update({k: v for k, v in os.environ.items() if k.startswith(('RAG_', 'GEMINI_', 'QDRANT_', 'SUPABASE_'))})
    try:
        config.update(dict(st.secrets))
    except (FileNotFoundError, KeyError):
        pass
    return config


def build_service(config):
    needed = ['GEMINI_API_KEY', 'GEMINI_QUERY_API_KEY', 'QDRANT_CLUSTER_ENDPOINT', 'QDRANT_API', 'RAG_QDRANT_COLLECTION',
              'SUPABASE_URL', 'SUPABASE_ANON_KEY', 'SUPABASE_SERVICE_ROLE_KEY',
              'SUPABASE_CONNECTION_STRING', 'SUPABASE_STORAGE_BUCKET']
    if config.get('RAG_CLOUD_ENABLED') != '1' or any(not config.get(key) for key in needed):
        raise ValueError('Cloud development is not enabled or configuration is incomplete.')
    auth = SupabaseAuth(config['SUPABASE_URL'], config['SUPABASE_ANON_KEY'])
    metadata = PostgresMetadata(lambda: psycopg.connect(config['SUPABASE_CONNECTION_STRING'], connect_timeout=10))
    files = SupabaseFiles(config['SUPABASE_URL'], config['SUPABASE_SERVICE_ROLE_KEY'], config['SUPABASE_STORAGE_BUCKET'])
    client = QdrantClient(url=config['QDRANT_CLUSTER_ENDPOINT'], api_key=config['QDRANT_API'], timeout=30, check_compatibility=False)
    index = QdrantStore(client, config['RAG_QDRANT_COLLECTION'])
    embedder = GeminiEmbedder(config['GEMINI_QUERY_API_KEY'])
    ingestion = CloudIngestion(metadata, files, index, embedder)
    return CloudRAG(auth, metadata, ingestion, index, embedder, GeminiAnswerer(config['GEMINI_API_KEY'], query_api_key=config['GEMINI_QUERY_API_KEY']))


try:
    if 'rag_service' not in st.session_state:
        st.session_state.rag_service = build_service(configuration())
    service = st.session_state.rag_service
except Exception:
    st.error('Cloud settings are incomplete. See the cloud setup instructions.')
    st.stop()

render(service)
