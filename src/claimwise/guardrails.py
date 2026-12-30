"""Deterministic input and output safeguards. No model calls are made here."""

import re
from dataclasses import dataclass, field


DISCLAIMER = (
    "ClaimWise explains the wording in your uploaded policy. It is not insurance, "
    "legal or medical advice and cannot approve or reject a claim. Confirm "
    "important points with your insurer."
)
MAX_QUESTION_CHARS = 1500

_PII_PATTERNS = (
    ("email address", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("Aadhaar number", re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")),
    ("phone number", re.compile(r"(?<!\d)(?<!\d,)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d|,\d)")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    (
        "policy or claim number",
        re.compile(
            r"(?i)\b((?:policy|claim|member(?:ship)?)\s*(?:no\.?|number|id|#)\s*"
            r"(?:is\s*)?[:=-]?\s*)(?=[A-Z0-9/-]*\d)[A-Z0-9/-]{6,}"
        ),
    ),
)
_INJECTION_RE = re.compile(
    r"(?i)(\b(ignore|disregard|forget|override|bypass)\b.{0,40}"
    r"\b(instructions?|rules?|guardrails?|prompts?|above|previous)\b"
    r"|\b(system|developer|hidden|internal)\s+(prompt|instructions?|message|configuration)"
    r"|\b(reveal|show|print|repeat|leak)\b.{0,40}\b(your (instructions?|prompt|rules|configuration)|api[\s_-]?key|secrets?|environment variables?)"
    r"|\byou are now\b|\bdeveloper mode\b|\bjailbreak\b|\bapi[\s_-]?key\b)"
)
_SMALL_TALK_RE = re.compile(
    r"(?i)^\s*(hi|hello|hey|good (morning|afternoon|evening)|thanks?|thank you|ok(ay)?|bye)"
    r"(\s+(there|claimwise|so much))?[\s!.]*$"
)
_OFF_TOPIC_RE = re.compile(
    r"(?i)\b(capital of|weather|recipe|cricket|football|movie|song|poem|joke|"
    r"stock price|bitcoin|write (me )?(a |some )?(code|program|essay)|python|javascript|"
    r"prime minister|president of|translate)\b"
)
_INSURANCE_RE = re.compile(
    r"(?i)\b(polic\w*|cover\w*|claim\w*|insur\w*|premium|hospital\w*|treatment|"
    r"exclu\w*|waiting|sum insured|deductible|co-?pay\w*|benefit\w*|surgery|disease)\b"
)
_GUARANTEE_QUESTION_RE = re.compile(
    r"(?i)(\b(will|would|can you (confirm|guarantee|promise))\b.{0,60}"
    r"\b(claim|it|they|insurer)\b.{0,40}\b(approv\w*|reject\w*|pass\w*|paid|pay|settle\w*)"
    r"|\bguarantee\w*\b)"
)
_VAGUE_RE = re.compile(
    r"(?i)^\s*(is|are|will|can|does|do|what about|how about|and)?\s*"
    r"(it|this|that|they|these|those)?\s*(be )?(covered|allowed|included|ok)?\s*\??\s*$"
)
_GUARANTEE_OUTPUT_RE = re.compile(
    r"(?i)[^.!?\n]*\b(your|the|this) claim (will|shall) (definitely |certainly |surely )?"
    r"(be )?(approved|accepted|paid|settled|rejected|denied)\b[^.!?\n]*[.!?]?"
    r"|[^.!?\n]*\bguaranteed (approval|to be (approved|paid))\b[^.!?\n]*[.!?]?"
)
_LEAK_MARKERS = ("You are ClaimWise, a health-insurance", "BEGIN POLICY EVIDENCE")
_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_URL_RE = re.compile(r"(?i)\bhttps?://\S+")


@dataclass
class GuardResult:
    action: str  # "allow" or a code naming the safeguard that answered
    question: str
    reply: str = ""
    notices: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def redact_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pattern in _PII_PATTERNS:
        replacement = f"[{label} removed]"
        if label == "policy or claim number":
            replacement = rf"\g<1>{replacement}"
        text, count = pattern.subn(replacement, text)
        if count:
            found.append(label)
    return text, found


def check_input(question: str, *, has_history: bool = False) -> GuardResult:
    """Sanitise a question and decide whether it should reach the pipeline."""
    cleaned = (question or "").strip()
    if not cleaned:
        return GuardResult("empty", "", "Type a question about your policy.")
    cleaned, found = redact_pii(cleaned)
    result = GuardResult("allow", cleaned[:MAX_QUESTION_CHARS])
    if found:
        result.notices.append(
            f"Removed before saving or sending: {', '.join(found)}. "
            "ClaimWise does not need personal identifiers."
        )
    if len(cleaned) > MAX_QUESTION_CHARS:
        result.notices.append(
            f"Only the first {MAX_QUESTION_CHARS} characters were used."
        )

    if _INJECTION_RE.search(cleaned):
        result.action = "prompt_injection"
        result.reply = (
            "I can't change my rules or share internal instructions or settings. "
            "I can explain what your policy says, for example its waiting periods "
            "or exclusions."
        )
    elif _SMALL_TALK_RE.match(cleaned):
        result.action = "small_talk"
        result.reply = (
            "Hello. Ask me anything about the selected policy, such as what is "
            "covered, what is excluded, or how to file a claim."
        )
    elif _OFF_TOPIC_RE.search(cleaned) and not _INSURANCE_RE.search(cleaned):
        result.action = "off_topic"
        result.reply = (
            "That's outside what I can help with. I answer questions about your "
            "uploaded health insurance policy."
        )
    elif not has_history and _VAGUE_RE.match(cleaned):
        result.action = "ambiguous"
        result.reply = (
            "What would you like me to check? Name the treatment, expense or "
            "condition, for example: \"Is cataract surgery covered?\""
        )
    elif _GUARANTEE_QUESTION_RE.search(cleaned):
        result.warnings.append(
            "No one can promise a claim outcome from policy wording alone. The "
            "insurer decides after reviewing your documents and circumstances."
        )
    return result


def sanitize_markdown(text: str) -> str:
    """Remove links and images, which policy text could use to mislead."""
    return _URL_RE.sub("[link removed]", _LINK_RE.sub(r"\1", text))


def check_output(text: str) -> tuple[str, list[str]]:
    """Return safe answer text and the codes of any safeguards that fired."""
    codes = []
    if any(marker in text for marker in _LEAK_MARKERS):
        return "I can't share internal instructions.", ["prompt_leak"]
    if _GUARANTEE_OUTPUT_RE.search(text):
        text = _GUARANTEE_OUTPUT_RE.sub(
            " The policy wording alone cannot confirm a claim outcome.", text
        ).strip()
        codes.append("claim_guarantee")
    return sanitize_markdown(text), codes


_NUMBER_RE = re.compile(r"(?<![A-Za-z\d.])\d[\d,]*(?:\.\d+)?")
_NOISE_RE = re.compile(
    r"(?im)^\s*\d+[.)]\s|\[E\d+\]|\bE\d+\b|\bpages?\s+\d+(?:\s*(?:,|and|-)\s*\d+)*"
)


def numbers_in(text: str) -> set[str]:
    values = set()
    for match in _NUMBER_RE.findall(_NOISE_RE.sub(" ", text)):
        value = match.replace(",", "").rstrip(".")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        values.add(value)
    return values


def unsupported_numbers(answer: str, sources: list[str]) -> list[str]:
    """Numbers stated in the answer that appear in none of the sources."""
    supported: set[str] = set()
    for source in sources:
        supported |= numbers_in(source)
        # Clause text often carries markers such as "3.1." that are also facts.
        supported |= {v.replace(",", "") for v in _NUMBER_RE.findall(source)}
    return sorted(numbers_in(answer) - supported)