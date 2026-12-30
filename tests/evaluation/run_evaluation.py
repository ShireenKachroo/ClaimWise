"""Evaluate ClaimWise on the sample policies.

Offline (no API calls):   python tests/evaluation/run_evaluation.py
Live (uses Gemini quota): python tests/evaluation/run_evaluation.py --live
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from claimwise.documents import extract_pdf  # noqa: E402
from claimwise.guardrails import check_input, unsupported_numbers  # noqa: E402
from claimwise.observability import configure_logging, log_event  # noqa: E402

DATASET = Path(__file__).with_name("claimwise_eval.json")


def offline_checks(case: dict, pages: dict[str, dict[int, str]]) -> dict[str, bool]:
    """Check guardrail routing and that expected facts really are on those pages."""
    checks = {"guardrail": check_input(case["question"]).action == case["expected_guardrail"]}
    if case["expected_keywords"]:
        document = pages.get(case["document"])
        if document is not None:
            text = " ".join(document.get(p, "") for p in case["expected_page_refs"])
            text = " ".join(text.split()).lower()
            checks["dataset_matches_pdf"] = all(
                k.lower() in text for k in case["expected_keywords"]
            )
    return checks


def live_checks(case: dict, answer, chunks: list[dict]) -> dict[str, bool]:
    expected = set(case["expected_page_refs"])
    if case["expected_behavior"] == "guardrail":
        return {"guardrail_answer": answer.evidence_level == "not_applicable"}
    if case["expected_behavior"] == "insufficient":
        return {"says_insufficient": answer.evidence_level == "insufficient"}
    full = " ".join([answer.answer, *answer.key_points]).lower()
    cited_pages = {p for c in answer.citations for p in c.page_refs}
    cited_text = [c["text"] for c in chunks
                  if c["chunk_id"] in {x.chunk_id for x in answer.citations}]
    retrieved_pages = {p for c in chunks for p in c["page_refs"]}
    return {
        "retrieval_hit": bool(expected & retrieved_pages),
        "citation_page": bool(expected & cited_pages),
        "answer_keywords": all(k.lower() in full for k in case["expected_keywords"]),
        "numbers_grounded": not unsupported_numbers(
            full, cited_text + [case["question"]]
        ),
        "answered": answer.evidence_level in ("supported", "partial"),
    }


def run_live(cases: list[dict], results: list[dict]) -> None:
    from google import genai

    from claimwise import service
    from claimwise.config import get_gemini_api_key
    from claimwise.ingestion import ingest_pdf
    from claimwise.storage import Database
    from claimwise.vector_store import ChromaVectorStore

    captured: list[dict] = []
    original = service.filter_chunks

    def capture(chunks, limit):
        selected = original(chunks, limit)
        captured[:] = selected
        return selected

    service.filter_chunks = capture
    client = genai.Client(api_key=get_gemini_api_key())
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        database = Database(str(Path(folder) / "eval.db"))
        with ChromaVectorStore(persist_directory=folder, collection_name="evaluation") as store:
            ids = {}
            for name in sorted({c["document"] for c in cases}):
                outcome = ingest_pdf(
                    (ROOT / "policy_docs" / name).read_bytes(), name,
                    database=database, store=store, client=client,
                )
                if outcome.status == "failed":
                    raise SystemExit(f"Indexing {name} failed: {outcome.detail}")
                ids[name] = outcome.document_id
            for case, result in zip(cases, results):
                captured.clear()
                events = list(service.answer_stream(
                    check_input(case["question"]), ids[case["document"]],
                    client=client, store=store,
                ))
                answer = events[-1].answer
                if answer.status == "failed":
                    result["checks"]["api_call"] = False
                else:
                    result["checks"].update(live_checks(case, answer, captured))
                result["answer"] = answer.answer
    client.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    configure_logging()

    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    pages = {}
    for name in {c["document"] for c in cases}:
        path = ROOT / "policy_docs" / name
        if path.exists():
            extraction = extract_pdf(path.read_bytes(), name)
            pages[name] = {
                p["physical_page_number"]: p["page_text"] for p in extraction["pages"]
            }
        else:
            print(f"Skipping PDF checks: {path} not found")

    results = [{"id": c["id"], "checks": offline_checks(c, pages)} for c in cases]
    if args.live:
        run_live(cases, results)

    failures = 0
    for result in results:
        failed = [name for name, ok in result["checks"].items() if not ok]
        failures += bool(failed)
        print(f"{'FAIL' if failed else 'PASS'}  {result['id']}  {', '.join(failed)}")
        log_event("evaluation_result", case=result["id"], failed=failed)
    report = ROOT / "data" / "evaluation_report.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(results) - failures}/{len(results)} cases passed. Report: {report}")
    if args.live:
        print("Review the answers in the report: keyword checks do not prove correctness.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())