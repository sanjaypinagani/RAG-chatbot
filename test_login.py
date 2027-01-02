from streamlit.testing.v1 import AppTest

def test_library_recovery(caplog):
    app = AppTest.from_string("""
from ui import render
import streamlit as st
class Service:
    def documents(self, token):
        raise RuntimeError("private-details")
if "started" not in st.session_state:
    st.session_state.started = True
    st.session_state.rag_token = "fake"
render(Service())
""").run()
    assert not app.exception and [b.label for b in app.button] == ["Retry", "Sign out"]
    assert "stage=documents" in caplog.text and "private-details" not in caplog.text
    app.button[0].click().run()
    assert app.error and not app.exception
    app.button[1].click().run()
    assert not app.exception and app.button[0].label == "Sign in"
