"""Streamlit interface and application entry point."""

import os
import time

import streamlit as st
from google import genai

from claimwise.config import get_gemini_api_key, get_max_upload_mb
from claimwise.guardrails import DISCLAIMER, check_input, sanitize_markdown
from claimwise.ingestion import ingest_pdf, is_indexed
from claimwise.observability import configure_logging, log_event
from claimwise.service import answer_stream
from claimwise.storage import Database
from claimwise.topics import navigation_entries, topic_for
from claimwise.vector_store import ChromaVectorStore


SUGGESTIONS = (
    "Give me an overview of this policy",
    "What waiting periods apply?",
    "Is there a limit on room rent?",
    "What is excluded?",
    "What documents do I need for a claim?",
    "How are pre-existing diseases treated?",
)

STYLE = """
<style>
.block-container {max-width: 50rem; padding-top: 3.5rem;}
h1, h2, h3 {letter-spacing: -0.01em;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
[data-testid="stSidebar"] button {justify-content: flex-start; text-align: left;}
[data-testid="stChatMessage"] {background: transparent; padding: .5rem 0;}
[class*="st-key-msg-"][class*="-user"] [data-testid="stChatMessage"] {
  background: rgba(128,128,128,.09); border-radius: 1rem; padding: .75rem 1rem;}
[class*="st-key-msg-"] {scroll-margin-top: 4.5rem; border-radius: 1rem;}
.cw-highlight {animation: cw-flash 2.2s ease-out;}
@keyframes cw-flash {0%, 40% {box-shadow: 0 0 0 2px #3b6fc4;} 100% {box-shadow: 0 0 0 2px transparent;}}
@media (prefers-reduced-motion: reduce) {.cw-highlight {animation: none; outline: 2px solid #3b6fc4;}}
</style>
"""


def _load_secrets() -> None:
    """Expose Streamlit secrets as environment variables for config.py."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, str):
                os.environ.setdefault(key, value)
    except Exception:
        pass  # No secrets file: rely on the environment or .env.


@st.cache_resource(show_spinner=False)
def _client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


@st.cache_resource(show_spinner=False)
def _store() -> ChromaVectorStore:
    return ChromaVectorStore()


@st.cache_resource(show_spinner=False)
def _database() -> Database:
    return Database()


def _md(text: str) -> str:
    """Stop rupee/dollar text from being read as maths."""
    return sanitize_markdown(text).replace("$", "\\$")


def _open(conversation_id: str | None) -> None:
    st.session_state.pop("answer_for", None)
    st.session_state.pop("scroll_to", None)
    if conversation_id:
        st.query_params["c"] = conversation_id
    else:
        st.query_params.clear()


def _jump(topic: str, message_ids: list[int]) -> None:
    """Scroll to a topic. Repeated clicks step through later mentions."""
    positions = st.session_state.setdefault("topic_position", {})
    key = f"{message_ids[0]}:{topic}"
    positions[key] = (positions.get(key, -1) + 1) % len(message_ids)
    st.session_state["scroll_to"] = (message_ids[positions[key]], time.time_ns())


def _sidebar(database: Database, conversation: dict | None, messages: list[dict]) -> None:
    with st.sidebar:
        st.subheader("ClaimWise")
        st.button(
            "New chat", icon=":material/edit_square:", width="stretch",
            on_click=_open, args=(None,),
        )

        entries = navigation_entries(messages)
        if entries:
            st.caption("In this chat")
            for entry in entries:
                count = len(entry["message_ids"])
                st.button(
                    entry["topic"] + (f" ({count})" if count > 1 else ""),
                    key=f"topic-{entry['message_ids'][0]}",
                    type="tertiary",
                    icon=":material/bookmark:",
                    on_click=_jump,
                    args=(entry["topic"], entry["message_ids"]),
                )

        if conversation:
            with st.popover("Rename or delete chat", width="stretch"):
                title = st.text_input(
                    "Chat name", value=conversation["title"],
                    key=f"title-{conversation['id']}", max_chars=80,
                )
                if st.button("Save name", key="rename"):
                    if database.rename_conversation(conversation["id"], title):
                        st.rerun()
                    st.error("Enter a name.")
                confirmed = st.checkbox(
                    "Delete this chat permanently. The policy is kept.",
                    key=f"confirm-{conversation['id']}",
                )
                if st.button("Delete chat", key="delete", disabled=not confirmed):
                    database.delete_conversation(conversation["id"])
                    log_event("conversation_deleted", conversation_id=conversation["id"])
                    _open(None)
                    st.rerun()

        conversations = database.list_conversations()
        if conversations:
            st.caption("Chats")
        for item in conversations:
            active = conversation is not None and item["id"] == conversation["id"]
            st.button(
                _md(item["title"]),
                key=f"chat-{item['id']}",
                type="secondary" if active else "tertiary",
                width="stretch",
                on_click=_open,
                args=(item["id"],),
            )


def _upload_panel(database: Database, store, client) -> None:
    uploaded = st.file_uploader(
        "Upload a health insurance policy (PDF)",
        type=["pdf"],
        max_upload_size=get_max_upload_mb(),
        disabled=client is None,
    )
    if uploaded is None:
        return
    if not st.button("Index policy", type="primary", disabled=client is None):
        return
    bar = st.progress(0.0, text="Uploading")
    result = ingest_pdf(
        uploaded.getvalue(),
        uploaded.name,
        database=database,
        store=store,
        client=client,
        on_progress=lambda fraction, label: bar.progress(fraction, text=label),
    )
    if result.status == "failed":
        bar.empty()
        st.error(result.message)
        with st.expander("Technical details"):
            st.code(result.detail)
        return
    st.session_state["next_document"] = result.document_id
    st.session_state["upload_notice"] = (result.status, result.message)
    st.rerun()


def _new_chat_screen(database: Database, store, client) -> str | None:
    st.title("Ask about your health policy")
    st.write("Get plain-language answers with the page and clause they come from.")

    notice = st.session_state.pop("upload_notice", None)
    if notice:
        (st.success if notice[0] == "indexed" else st.info)(notice[1])

    documents = {d["id"]: d for d in database.list_documents()}
    selected = None
    if documents:
        wanted = st.session_state.pop("next_document", None)
        if wanted in documents:
            st.session_state["document_choice"] = wanted
        selected = st.selectbox(
            "Policy",
            list(documents),
            format_func=lambda key: documents[key]["filename"],
            key="document_choice",
        )
        _document_details(documents[selected])
        with st.expander("Upload another policy"):
            _upload_panel(database, store, client)
        st.caption("Try one of these")
        columns = st.columns(2)
        for index, question in enumerate(SUGGESTIONS):
            if columns[index % 2].button(
                question, width="stretch", key=f"suggest-{index}",
                disabled=client is None,
            ):
                st.session_state["pending_question"] = question
    else:
        _upload_panel(database, store, client)
        st.info("Upload a policy to start asking questions.")
    return selected


def _document_details(document: dict) -> None:
    st.caption(
        f"{document['pages']} pages, {document['chunks']} indexed passages, "
        f"{document['size_bytes'] / 1024 / 1024:.1f} MB, "
        f"added {document['created_at'][:10]}"
    )
    if document["warnings"]:
        st.warning(
            f"{document['warnings']} extraction warnings. Some pages may have "
            "little or no readable text."
        )


def _render_answer(message: dict) -> None:
    data = message["payload"]
    status = data.get("status")
    level = data.get("evidence_level")
    text = _md(message["content"])
    if status == "failed":
        st.error(text)
        with st.expander("Technical details"):
            st.code(
                f"error: {', '.join(data.get('errors', []))}\n"
                f"request: {data.get('request_id')}"
            )
        return
    if level == "insufficient":
        st.warning(text)
    else:
        st.markdown(text)
    if data.get("key_points"):
        st.markdown("**Key points**")
        st.markdown("\n".join(f"- {_md(point)}" for point in data["key_points"]))
    for warning in data.get("warnings", []):
        st.warning(_md(warning))
    if data.get("limitations"):
        st.info("\n".join(f"- {_md(item)}" for item in data["limitations"]))

    citations = data.get("citations", [])
    if level == "supported":
        st.caption(":green[Backed by cited policy wording]")
    elif level == "partial":
        st.caption(":orange[Partly verified. Check the cited wording]")
    elif level == "insufficient":
        st.caption(":orange[Not enough evidence in the policy]")
    if citations:
        with st.expander(f"Policy evidence ({len(citations)})"):
            for citation in citations:
                pages = ", ".join(map(str, citation["page_refs"])) or "unknown"
                st.markdown(f"**{_md(citation['section'])}**, PDF page {pages}")
                st.text(citation["excerpt"])
                st.caption(f"Reference: {citation['chunk_id'][-16:]}")


def _render_messages(messages: list[dict]) -> None:
    for message in messages:
        with st.container(key=f"msg-{message['id']}-{message['role']}"):
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.markdown(_md(message["content"]))
                    for notice in message["payload"].get("notices", []):
                        st.info(notice)
                else:
                    _render_answer(message)


def _generate(database, store, client, conversation, messages) -> None:
    """Stream the answer to the last user message, then save it."""
    question = messages[-1]
    history = messages[:-1]
    with st.chat_message("assistant"):
        status = st.empty()
        draft = st.empty()
        note = st.empty()
        final = None
        try:
            if not is_indexed(store, conversation["document_id"]):
                st.error("This policy's index is missing. Upload the PDF again.")
                return
            guard = check_input(question["content"], has_history=bool(history))
            for event in answer_stream(
                guard,
                conversation["document_id"],
                client=client,
                store=store,
                history=history,
                conversation_id=conversation["id"],
            ):
                if event.kind == "status":
                    status.info(event.text, icon=":material/hourglass_top:")
                elif event.kind == "delta":
                    status.empty()
                    draft.markdown(_md(event.text) + " ▌")
                    note.caption("Draft. Citations are checked when it finishes.")
                else:
                    final = event.answer
        except Exception as exc:
            log_event("ui_answer_error", conversation_id=conversation["id"],
                      error=type(exc).__name__)
            status.empty()
            st.error("Something went wrong while answering. Please retry.")
            return
    database.add_message(
        conversation["id"], "assistant", final.answer,
        payload=final.model_dump(mode="json"),
    )
    st.rerun()


def _scroll() -> None:
    target = st.session_state.pop("scroll_to", None)
    if not target:
        return
    message_id, nonce = target
    # message_id is an integer from SQLite, so it is safe to place in the script.
    st.html(
        f"""<script>
        // {nonce}
        (() => {{
          const go = () => {{
            const el = document.querySelector('.st-key-msg-{int(message_id)}-user');
            if (!el) return;
            el.scrollIntoView({{block: 'start'}});
            el.classList.remove('cw-highlight'); void el.offsetWidth;
            el.classList.add('cw-highlight');
          }};
          [50, 300, 700].forEach(delay => setTimeout(go, delay));
        }})();
        </script>""",
        unsafe_allow_javascript=True,
    )


def _submit(database, conversation, messages, document_id: str, question: str) -> None:
    guard = check_input(question, has_history=bool(messages))
    if guard.action == "empty":
        return
    previous = next(
        (m["topic"] for m in reversed(messages) if m["role"] == "user" and m["topic"]),
        None,
    )
    topic = topic_for(guard.question, previous) if guard.action == "allow" else None
    if conversation is None:
        title = topic or "New chat"
        conversation_id = database.create_conversation(document_id, title)
        log_event("conversation_created", conversation_id=conversation_id)
    else:
        conversation_id = conversation["id"]
    # Questions answered by a safeguard get no topic bookmark.
    message_id = database.add_message(
        conversation_id, "user", guard.question,
        topic=topic, payload={"notices": guard.notices},
    )
    _open(conversation_id)
    st.session_state["answer_for"] = message_id
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="ClaimWise", page_icon=":material/health_and_safety:")
    _load_secrets()
    configure_logging()
    st.html(STYLE)

    try:
        database, store = _database(), _store()
    except Exception as exc:
        log_event("startup_failed", error=type(exc).__name__)
        st.error("ClaimWise could not open its local database. Check folder permissions.")
        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")
        st.stop()

    api_key = get_gemini_api_key()
    client = _client(api_key) if api_key else None
    if client is None:
        st.error("Set GEMINI_API_KEY in a .env file or Streamlit secrets, then restart.")

    conversation_id = st.query_params.get("c")
    conversation = database.get_conversation(conversation_id) if conversation_id else None
    messages = database.get_messages(conversation["id"]) if conversation else []
    _sidebar(database, conversation, messages)

    # A single slot holds the start screen, so opening a chat clears it at once
    # instead of leaving stale widgets on screen while an answer streams.
    start_screen = st.empty()
    if conversation:
        document_id = conversation["document_id"]
        document = database.get_document(document_id)
        st.caption(f"Policy: {_md(document['filename'])}")
        _render_messages(messages)
    else:
        with start_screen.container():
            document_id = _new_chat_screen(database, store, client)

    # The answer streams into this slot, above the disclaimer.
    answer_slot = st.container()
    waiting = bool(messages) and messages[-1]["role"] == "user"
    failed = bool(messages) and messages[-1]["payload"].get("status") == "failed"
    generate = (
        waiting
        and client is not None
        and st.session_state.get("answer_for") == messages[-1]["id"]
    )
    if client and (failed or (waiting and not generate)):
        with answer_slot:
            if waiting:
                st.info("This question doesn't have an answer yet.")
            if st.button("Retry answer", icon=":material/refresh:"):
                if not waiting:
                    database.delete_message(messages[-1]["id"])
                    messages = messages[:-1]
                st.session_state["answer_for"] = messages[-1]["id"]
                st.rerun()

    st.caption(DISCLAIMER)
    _scroll()

    typed = st.chat_input(
        "Ask about your policy" if document_id else "Upload a policy to begin",
        disabled=client is None or not document_id,
        max_chars=1500,
    )
    question = typed or st.session_state.pop("pending_question", None)
    if question and document_id and client:
        _submit(database, conversation, messages, document_id, question)
    elif generate:
        st.session_state.pop("answer_for")
        with answer_slot:
            _generate(database, store, client, conversation, messages)


if __name__ == "__main__":
    main()