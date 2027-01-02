# Document RAG

[Open the live app on Streamlit](https://rag-chatbot-cuq2ugprs7bfxl9ftudqtz.streamlit.app/)

Upload a PDF or text file, ask questions about it, and return to saved conversations from the sidebar.

## Try it in a minute

1. Sign in or create an account.
2. Save the sentence “The library opens at 9 am on Saturdays.” in a file named `hours.txt`.
3. Click **＋ Add document** below the toolbar. Choose the file and click **Add to library**.
4. Once the file is ready, ask “What time does the library open on Saturday?” Check the response against the file.
5. Open **Files** in the sidebar to remove the test file when finished.

Each account can keep up to three documents. Each file can be up to 10 MB, and PDFs can have up to 20 pages. Use non-sensitive samples when testing. Uploaded documents and chat history are stored by cloud services.

## How it works

Streamlit runs [app.py](app.py) and [ui.py](ui.py). Supabase handles authentication, file storage and PostgreSQL records. The app extracts text with PyMuPDF and uses Tesseract for scans. Retrieval combines keyword matches with Qdrant vector search. Gemini provides embeddings and generates answers.

## Run locally

Use Python 3.12 in a virtual environment and install the system packages in [packages.txt](packages.txt) for OCR.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app requires a provisioned Supabase project with the expected database tables and private bucket, a Qdrant collection, and Gemini access. Use isolated development resources for local work. Starting the app does not create the database schema.

Configure the following keys in a private local environment or in Streamlit Secrets. Keep credentials out of Git.

- Supabase — `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_CONNECTION_STRING`, `SUPABASE_STORAGE_BUCKET`
- Qdrant — `QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API`, `RAG_QDRANT_COLLECTION`
- Gemini — `GEMINI_API_KEY`, `GEMINI_QUERY_API_KEY`
- Cloud access — set `RAG_CLOUD_ENABLED` to the string `"1"` after configuring the services.
