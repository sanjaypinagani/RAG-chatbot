"""Streamlit interface for authenticated document chat."""
import logging
from pathlib import Path
import streamlit as st

from src.api.errors import DocumentProcessingError
from src.api.supabase_auth import AuthenticationError
from src.ingest.general import IngestionError

STYLE = """
<style>
[data-testid="stForm"] {color-scheme: light; color:#202123; background:#fff;}
[data-testid="stForm"] label p, [data-testid="stTabs"] [role="tab"]:not([aria-selected="true"]) p {color:#343a43 !important;}
[data-testid="stForm"] [data-baseweb="input"],
[data-testid="stForm"] [data-baseweb="base-input"],
[data-testid="stForm"] input, [data-testid="stForm"] button {
    background:#f4f6f8 !important; color:#202123 !important; -webkit-text-fill-color:#202123;
}
[data-testid="stForm"] [data-baseweb="input"]:focus-within {outline:2px solid #226c52;}
[data-testid="stFormSubmitButton"] button {background:#17664d !important; color:white !important; -webkit-text-fill-color:white;}

.stApp {background: #ffffff; color: #202123; font-family: system-ui, sans-serif;}
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"] {display: none;}
.stale, [data-stale="true"] {opacity: 1 !important;}
[data-testid="stMain"]:has(.rag-chat-loading) [data-stale="true"],
[data-testid="stMain"]:has(.rag-chat-loading) .stale {visibility: hidden;}
[data-testid="stMain"]:has(.rag-chat-loading) .st-key-rag_welcome {display: none;}
[data-testid="stSidebar"] {background: #f7f7f8; border-right: 1px solid #e6e6e8;}
[data-testid="stMainBlockContainer"] {max-width: 960px; padding-top: 4.5rem !important; padding-bottom: 1rem !important;}
[data-testid="stHeader"] {background: transparent; pointer-events: none;}
[data-testid="stHeader"] button {pointer-events: auto;}
[data-testid="stChatMessage"] {background: transparent; border: 0; padding: .65rem 0; align-items: flex-end;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {flex-direction: row-reverse;}
[data-testid="stChatMessageContent"] {flex: 0 1 auto !important; margin: 0 !important; max-width: min(78%, 660px); padding: .75rem 1rem; border-radius: 18px 18px 18px 5px; background: #f1f2f4; overflow-wrap: anywhere;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {background: #e2f2e8; border-radius: 18px 18px 5px 18px;}
[data-testid="stChatMessageContent"] [data-testid="stText"] {white-space: pre-wrap; overflow-wrap: anywhere;}
[data-testid="stBottom"] {background: #ffffff !important;}
[data-testid="stBottom"] > div {background:#ffffff !important;}
[data-testid="stFileUploaderDropzoneInstructions"] {display: none;}
[data-testid="stChatInput"] > div {background:#f7f7f8; border:1px solid #d9dadd; border-radius:24px; box-shadow:0 2px 8px rgba(0,0,0,.05); padding:12px 16px;}
[data-testid="stChatInput"] textarea {background:transparent !important; color:#202123; border-radius:0;}
[data-testid="stChatInputSubmitButton"] {border-radius:50%;}
[data-testid="stSidebar"] button {border-radius: 10px; background-color: #f7f7f8;}
h1,h2,h3,h4,h5,h6 {color: #202123; font-family: system-ui, sans-serif !important;}
.rag-subtitle {color: #62666d; font-size: .94rem; margin-top: -.55rem;}
.st-key-rag_upload {
    position: fixed; top: 4.5rem; right: 1.5rem;
    width: fit-content !important; z-index: 100;
}
@media (max-width: 640px) {.st-key-rag_upload {right: .75rem;}}
[data-testid="stMainBlockContainer"]:has(.st-key-rag_upload) {padding-top: 8rem !important;}
.st-key-rag_upload [data-testid="stPopover"] {width:auto;}
.st-key-rag_upload [data-testid="stPopoverButton"] {background:#fff; color:#202123; border:1px solid #b7bbc1; box-shadow:0 2px 8px rgba(0,0,0,.1);}
.st-key-rag_welcome {min-height:55vh; display:flex; align-items:center; justify-content:center; width:100%;}
.st-key-rag_welcome [data-testid="stVerticalBlock"] {width:100%; align-items:center; text-align:center; gap:.35rem;}
[data-testid="stMarkdownContainer"] p.rag-welcome-title {font-size:clamp(2.15rem, 4vw, 3.25rem) !important; line-height:1.2; font-weight:700; color:#202123; text-align:center; margin:0;}
[data-testid="stMarkdownContainer"] p.rag-welcome-caption {font-size:1.35rem !important; color:#62666d; text-align:center; margin:0;}
@media (max-width: 640px) {[data-testid="stMarkdownContainer"] p.rag-welcome-title {font-size:1.9rem !important;}}
.rag-chat-loading {position:fixed; inset:0; z-index:999; display:flex; flex-direction:column; justify-content:center; align-items:center; gap:.65rem; color:#444950; background:rgba(255,255,255,.68);}
.rag-chat-loading span {width:24px; height:24px; border:3px solid #e2e4e7; border-top-color:#62666d; border-radius:50%; animation:rag-spin .8s linear infinite;}
@keyframes rag-spin {to {transform:rotate(360deg);}}
.rag-typing {display:flex; gap:5px; align-items:center; min-height:18px;}
.rag-typing span {width:7px; height:7px; background:#7b8088; border-radius:50%; animation:rag-bounce 1.15s infinite ease-in-out;}
.rag-typing span:nth-child(2) {animation-delay:.15s;} .rag-typing span:nth-child(3) {animation-delay:.3s;}
@keyframes rag-bounce {0%, 60%, 100% {transform:translateY(0); opacity:.45;} 30% {transform:translateY(-5px); opacity:1;}}
@media (prefers-reduced-motion: reduce) {.rag-typing span, .rag-chat-loading span {animation:none;}}
</style>
"""


def index_message(exc):
    if isinstance(exc, (IngestionError, DocumentProcessingError, AuthenticationError)):
        return str(exc)
    if isinstance(exc, ValueError) and str(exc) in ('Document limit reached', 'Daily usage limit reached'):
        return str(exc) + '.'
    if isinstance(exc, RuntimeError) and str(exc).startswith('Another document is being processed'):
        return 'Another document is being processed. Please try again shortly.'
    return 'Could not index this document. Please try again later.'


def select_chat(chat_id):
    st.session_state.rag_active_chat = chat_id
    st.session_state.rag_loading_chat = True


def submit_question():
    st.session_state.rag_pending_question = st.session_state.get('rag_question', '')


def sign_out():
    st.session_state.rag_signing_out = True


def begin_signin():
    if not st.session_state.get('rag_signing_in'):
        st.session_state.rag_signin_pending = (st.session_state.get('rag_signin_email', ''), st.session_state.get('rag_signin_password', ''))
        st.session_state.rag_signing_in = True


def render(service):
    st.markdown(STYLE, unsafe_allow_html=True)
    if st.session_state.pop('rag_signing_out', False):
        st.markdown('<div class="rag-chat-loading" role="status">Signing out<span></span></div>', unsafe_allow_html=True)
        st.session_state.pop('rag_token', None)
        st.session_state.pop('rag_active_chat', None)
        st.session_state.pop('rag_view_cache', None)
        st.rerun()
    if not st.session_state.get('rag_token'):
        st.title('Document RAG')
        st.caption('Sign in to chat with your documents.')
        sign_in, register = st.tabs(['Sign in', 'Create account'])
        with sign_in:
            signing_in = st.session_state.get('rag_signing_in', False)
            if not signing_in and 'rag_restore_email' in st.session_state:
                st.session_state.rag_signin_email = st.session_state.pop('rag_restore_email')
                st.session_state.rag_signin_password = st.session_state.pop('rag_restore_password', '')
            with st.form('signin'):
                email = st.text_input('Email', key='rag_signin_email', disabled=signing_in)
                password = st.text_input('Password', type='password', key='rag_signin_password', disabled=signing_in)
                st.form_submit_button('Signing in…' if signing_in else 'Sign in', disabled=signing_in, on_click=begin_signin)
            if signing_in:
                email, password = st.session_state.pop('rag_signin_pending', ('', ''))
                try:
                    st.session_state.rag_token = service.auth.sign_in(email, password)['access_token']
                except AuthenticationError as exc:
                    st.session_state.rag_restore_email = email
                    st.session_state.rag_restore_password = password
                    st.session_state.rag_signin_error = str(exc)
                except Exception:
                    st.session_state.rag_restore_email = email
                    st.session_state.rag_restore_password = password
                    st.session_state.rag_signin_error = 'Sign-in is unavailable. Please try again later.'
                finally:
                    st.session_state.rag_signing_in = False
                st.rerun()
            if error := st.session_state.pop('rag_signin_error', None):
                st.error(error)
        with register:
            with st.form('signup', clear_on_submit=True):
                email = st.text_input('Email address')
                password = st.text_input('Choose a password', type='password')
                submitted = st.form_submit_button('Create account')
            if submitted:
                try:
                    service.auth.sign_up(email, password)
                    st.success('Check your email for a confirmation link if required, then sign in.')
                except AuthenticationError as exc:
                    st.error(str(exc))
                except Exception:
                    st.error('Sign-up is unavailable. Please try again later.')
        return

    pending_question = st.session_state.pop('rag_pending_question', None)

    loading_chat = st.empty()
    if st.session_state.get('rag_loading_chat'):
        loading_chat.markdown('<div class="rag-chat-loading" role="status">Loading<span></span></div>', unsafe_allow_html=True)
    token = st.session_state.rag_token
    active = st.session_state.get('rag_active_chat')
    stage = 'cache'
    try:
        if pending_question and st.session_state.get('rag_view_cache', {}).get('active') == active:
            cached = st.session_state.rag_view_cache
            documents, conversations = cached['documents'], cached['conversations']
        else:
            stage = 'documents'
            documents = service.documents(token)
            stage = 'conversations'
            conversations = service.conversations(token)
    except AuthenticationError:
        st.session_state.pop('rag_token', None)
        st.warning('Your session expired. Please sign in again.')
        return
    except Exception as exc:
        # Provider messages can include connection details. Log only the category.
        logging.getLogger(__name__).error(
            'Library load failed stage=%s type=%s sqlstate=%s',
            stage, type(exc).__name__, getattr(exc, 'sqlstate', None))
        st.session_state.pop('rag_loading_chat', None)
        loading_chat.empty()
        st.error('Unable to load your files or chat history. Retry or sign out.')
        st.button('Retry')
        st.button('Sign out', on_click=sign_out)
        return

    with st.sidebar:
        st.markdown('### ◈ Document RAG')
        st.button('＋  New chat', use_container_width=True, on_click=select_chat, args=(None,))
        st.markdown('##### Your chats')
        if not conversations:
            st.caption('Your conversations will appear here.')
        for conversation in conversations:
            st.button(conversation['title'], key='chat-' + conversation['id'], use_container_width=True,
                      on_click=select_chat, args=(conversation['id'],))
        with st.expander(f'Files  ·  {len(documents)}/3'):
            if not documents:
                st.caption('No files added yet.')
            for document in documents:
                st.text(document['filename'])
                st.caption(document['status'].capitalize())
                if st.button('Remove', key='delete-' + document['id'], disabled=document['status'] == 'processing'):
                    try:
                        if not service.delete(token, document['id']):
                            st.error('This file could not be removed. Please try again.')
                        else:
                            st.rerun()
                    except Exception:
                        st.error('Deletion could not be completed. Please retry.')
            st.caption('Removing a file does not erase earlier chat answers.')
        st.divider()
        st.button('Sign out', use_container_width=True, on_click=sign_out)

    question = st.chat_input('Ask about your documents', key='rag_question', on_submit=submit_question)
    with st.container(key='rag_upload', horizontal_alignment='right'):
        with st.popover('＋ Add document'):
            st.caption('PDF or TXT · 10 MB maximum · PDFs up to 20 pages')
            upload = st.file_uploader('Choose a file', type=['pdf', 'txt'])
            if len(documents) >= 3:
                st.info('Remove a file before adding another. The limit is three documents.')
            if upload and st.button('Add to library', type='primary', disabled=len(documents) >= 3):
                try:
                    with st.spinner('Extracting and indexing…'):
                        service.add(token, Path(upload.name).name, upload.getvalue())
                    st.session_state.rag_notice = 'Document added to your library.'
                    st.rerun()
                except Exception as exc:
                    st.error(index_message(exc))
    if notice := st.session_state.pop('rag_notice', None):
        st.success(notice)
    try:
        if pending_question and st.session_state.get('rag_view_cache', {}).get('active') == active:
            messages = st.session_state.rag_view_cache['messages']
        else:
            messages = service.messages(token, active) if active else []
            st.session_state.rag_view_cache = {'active': active, 'documents': documents, 'conversations': conversations, 'messages': messages}
    except Exception:
        loading_chat.empty()
        st.session_state.pop('rag_loading_chat', None)
        st.error('This conversation is unavailable. Please select another chat.')
        return
    loading_chat.empty()
    st.session_state.pop('rag_loading_chat', None)
    if not active and not messages and not question and not pending_question:
        with st.container(key='rag_welcome'):
            st.markdown('<p class="rag-welcome-title">What would you like to know?</p>', unsafe_allow_html=True)
            st.markdown('<p class="rag-welcome-caption">Add a document, then ask a question about it.</p>', unsafe_allow_html=True)
    for message in messages:
        with st.chat_message(message['role']):
            st.text(message['text'])
            for source in message.get('sources', []):
                label = f"[{source['number']}] {source['filename']}"
                if source['page'] is not None:
                    label += f" · page {source['page']}"
                with st.expander(label):
                    st.text(source['text'])
    if pending_question:
        with st.chat_message('user'):
            st.text(pending_question)
        with st.chat_message('assistant'):
            st.markdown('<div class="rag-typing" role="status" aria-label="Assistant is replying"><span></span><span></span><span></span></div>', unsafe_allow_html=True)
        try:
            st.session_state.rag_active_chat = service.chat(
                token, pending_question, active)
            st.rerun()
        except ValueError as exc:
            st.error(str(exc) if str(exc) in ('Daily usage limit reached', 'Question must contain 1 to 2000 characters') else 'Could not answer that question. Please try again.')
        except Exception:
            st.error('The answer could not be prepared. Please try again later.')

