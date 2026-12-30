"""Conversation persistence and topic navigation."""

from claimwise.storage import Database
from claimwise.topics import navigation_entries, topic_for


def _policy(database):
    database.save_document("doc", "policy.pdf", pages=3, chunks=4, size_bytes=10)


def test_conversation_survives_reopening_and_continues(database):
    _policy(database)
    chat = database.create_conversation("doc", "Waiting periods")
    first = database.add_message(chat, "user", "Waiting periods?", topic="Waiting periods")
    database.add_message(chat, "assistant", "36 months", payload={"citations": [1]})

    reopened = Database(database.path)
    reopened.add_message(chat, "user", "Room rent?", topic="Room rent limits")
    messages = reopened.get_messages(chat)
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[0]["id"] == first
    assert messages[1]["payload"] == {"citations": [1]}
    assert [e["topic"] for e in navigation_entries(messages)] == [
        "Waiting periods", "Room rent limits",
    ]


def test_rename_and_delete_keep_the_policy(database):
    _policy(database)
    chat = database.create_conversation("doc", "Old")
    other = database.create_conversation("doc", "Other")
    database.add_message(chat, "user", "hello")
    assert database.rename_conversation(chat, "  New name ")
    assert not database.rename_conversation(chat, "  ")
    assert database.get_conversation(chat)["title"] == "New name"
    database.delete_conversation(chat)
    assert database.get_messages(chat) == []
    assert [c["id"] for c in database.list_conversations()] == [other]
    assert database.get_document("doc")


def test_navigation_merges_repeated_topics():
    messages = [
        {"id": 1, "role": "user", "topic": "Exclusions"},
        {"id": 2, "role": "assistant", "topic": None},
        {"id": 3, "role": "user", "topic": "exclusions"},
        {"id": 5, "role": "user", "topic": None},
    ]
    assert navigation_entries(messages) == [
        {"topic": "Exclusions", "message_ids": [1, 3]}
    ]


def test_topic_labels():
    assert topic_for("Waiting period for pre-existing diseases?") == "Pre-existing diseases"
    assert topic_for("Is maternity covered?") == "Maternity coverage"
    assert topic_for("and what about it?", "Exclusions") == "Exclusions"
    assert topic_for("Is cataract surgery covered?") == "Cataract surgery"