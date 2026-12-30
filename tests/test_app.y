"""Run the real Streamlit script with a fake Gemini client."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from claimwise.storage import Database
from claimwise.vector_store import ChromaVectorStore

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.fixture
def app(client, policy_chunk, monkeypatch):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr("google.genai.Client", lambda **_kwargs: client)
    with ChromaVectorStore() as store:
        store.index_chunks([policy_chunk], [[0.0, 0.0]])
    Database().save_document("doc", "policy.pdf", pages=3, chunks=1, size_bytes=1000)
    yield AppTest.from_file(APP, default_timeout=30)
    st.cache_resource.clear()


def test_ask_reopen_continue_and_navigate(app):
    app.run()
    assert not app.exception
    app.chat_input[0].set_value("Is there a room rent limit?").run()
    assert not app.exception

    database = Database()
    chat = database.list_conversations()[0]
    messages = database.get_messages(chat["id"])
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["payload"]["evidence_level"] == "supported"
    assert any(b.label == "Room rent limits" for b in app.sidebar.button)

    # A new session, as after a browser refresh, reopens the same chat.
    reopened = AppTest.from_file(APP, default_timeout=30)
    reopened.query_params["c"] = chat["id"]
    reopened.run()
    assert len(reopened.chat_message) == 2
    reopened.chat_input[0].set_value("What are the exclusions?").run()
    assert not reopened.exception
    assert len(database.get_messages(chat["id"])) == 4
    next(b for b in reopened.sidebar.button if b.label == "Exclusions").click().run()
    assert not reopened.exception


def test_rename_and_delete_from_sidebar(app):
    database = Database()
    chat = database.create_conversation("doc", "Original")
    app.query_params["c"] = chat
    app.run()
    app.sidebar.text_input[0].set_value("Renamed")
    app.sidebar.button(key="rename").click().run()
    assert database.get_conversation(chat)["title"] == "Renamed"
    app.sidebar.checkbox[0].check().run()
    app.sidebar.button(key="delete").click().run()
    assert not app.exception
    assert database.list_conversations() == []
    assert database.get_document("doc")


def test_failed_answer_shows_error_and_can_be_retried(app, client):
    working = client.models.generate_content_stream.side_effect
    client.models.generate_content_stream.side_effect = RuntimeError("offline")
    app.run()
    app.chat_input[0].set_value("Is there a room rent limit?").run()
    assert any("interrupted" in error.value for error in app.error)

    client.models.generate_content_stream.side_effect = working
    next(b for b in app.button if b.label == "Retry answer").click().run()
    database = Database()
    messages = database.get_messages(database.list_conversations()[0]["id"])
    assert [m["payload"].get("status") for m in messages] == [None, "completed"]