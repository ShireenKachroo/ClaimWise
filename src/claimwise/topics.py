"""Deterministic topic labels for in-chat navigation."""

import re


# Order matters: the first match wins, so specific topics come first.
_TOPICS = (
    ("Pre-existing diseases", r"pre[\s-]?existing|\bPED\b"),
    ("Waiting periods", r"waiting[\s-]?period|cooling[\s-]?off"),
    ("Room rent limits", r"room[\s-]?rent|room categor|\bICU\b"),
    ("Maternity coverage", r"maternity|pregnan|childbirth|newborn|\bIVF\b"),
    ("Pre and post hospitalisation", r"(pre|post)[\s-]?hospitali[sz]ation"),
    ("Co-payment", r"co[\s-]?pay"),
    ("Deductible", r"deductible"),
    ("Sub-limits", r"sub[\s-]?limit|capping"),
    ("Ambulance cover", r"ambulance"),
    ("AYUSH treatment", r"ayush|ayurved|homeopath"),
    ("Day care treatment", r"day[\s-]?care"),
    ("Dental treatment", r"dental|tooth|teeth"),
    ("Exclusions", r"exclu|not covered"),
    ("Claim process", r"\bclaims?\b|reimburse|cashless|documents? (required|needed)"),
    ("Renewal and cancellation", r"renew|cancel|grace period|portab|free[\s-]?look"),
    ("Premium and discounts", r"premium|discount"),
    ("Bonus and restore benefits", r"bonus|restore|reassure|plus benefit"),
    ("Sum insured", r"sum insured"),
    ("Policy overview", r"overview|summar|main (benefits|features)|key (benefits|features)|what (is|does) (this|the) policy"),
    ("Hospitalisation cover", r"hospitali[sz]"),
)
_STOP_WORDS = set(
    "a an the is are was does do did can could will would what which how when why "
    "who where my me i it this that these those of for to in on and or any about "
    "policy cover covered coverage under with be have has if there please tell "
    "explain more also".split()
)


def match_topic(text: str) -> str | None:
    for label, pattern in _TOPICS:
        if re.search(pattern, text or "", re.IGNORECASE):
            return label
    return None


def topic_for(question: str, previous: str | None = None) -> str | None:
    """Label a question; vague follow-ups stay under the previous topic."""
    matched = match_topic(question)
    if matched:
        return matched
    words = [
        word
        for word in re.findall(r"[A-Za-z][A-Za-z-]+", question)
        if word.lower() not in _STOP_WORDS
    ]
    if not words:
        return previous
    label = " ".join(words[:4])
    return label[0].upper() + label[1:]


def navigation_entries(messages: list[dict]) -> list[dict]:
    """Group user messages by topic, keeping the order topics first appeared."""
    grouped: dict[str, dict] = {}
    for message in messages:
        topic = message.get("topic")
        if message.get("role") != "user" or not topic:
            continue
        entry = grouped.setdefault(
            topic.casefold(), {"topic": topic, "message_ids": []}
        )
        entry["message_ids"].append(message["id"])
    return list(grouped.values())