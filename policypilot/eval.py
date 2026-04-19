"""Local evaluation: calculator smoke tests + retrieval precision/latency vs demo targets."""

from __future__ import annotations

import argparse
import statistics
import sys
import time

from tools import format_result, safe_calculate

# 12 handwritten questions: expected_source must appear in retriever top-3 chunks.
CASES = [
    {"q": "What is the domestic meal cap?", "expected_source": "travel_policy.md"},
    {"q": "What is the nightly lodging cap before tax?", "expected_source": "travel_policy.md"},
    {"q": "When are receipts required for a single expense?", "expected_source": "travel_policy.md"},
    {"q": "Is airport rideshare reimbursable?", "expected_source": "travel_policy.md"},
    {"q": "Is alcohol reimbursable?", "expected_source": "travel_policy.md"},
    {"q": "How fast must Severity 1 incidents page the on-call?", "expected_source": "security_incident.md"},
    {"q": "How soon must an incident commander be assigned?", "expected_source": "security_incident.md"},
    {"q": "How long do we have to publish a written postmortem?", "expected_source": "security_incident.md"},
    {"q": "What is the PTO carryover cap at year end?", "expected_source": "pto_policy.md"},
    {"q": "How many PTO days do full-time employees accrue per month?", "expected_source": "pto_policy.md"},
    {"q": "When is manager approval required for PTO?", "expected_source": "pto_policy.md"},
    {"q": "What is the lodging cap per night?", "expected_source": "travel_policy.md"},
]

# Practical demo targets (local index already built; network varies for e2e).
TARGET_PRECISION_AT_3 = 0.80
TARGET_P50_RETRIEVAL_MS = 300.0
TARGET_E2E_ANSWER_S = 4.0


def _test_calculator() -> None:
    assert format_result(safe_calculate("59 * 2")) == "118"
    assert format_result(safe_calculate("143 - 118")) == "25"
    print("calculator: ok")


def run_retrieval_eval() -> dict[str, float]:
    """Precision@3 and retrieval latencies (ms)."""
    from rag import get_retriever

    retriever = get_retriever()
    hits = 0
    latencies_ms: list[float] = []

    for case in CASES:
        t0 = time.perf_counter()
        docs = retriever.invoke(case["q"])
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        top_sources = [d.metadata.get("source") for d in docs[:3]]
        if case["expected_source"] in top_sources:
            hits += 1

    sorted_lat = sorted(latencies_ms)
    p95_idx = max(0, min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1)))))

    precision = hits / len(CASES)
    p50 = statistics.median(latencies_ms)
    out = {
        "precision_at_3": round(precision, 3),
        "p50_retrieval_ms": round(p50, 1),
        "p95_retrieval_ms": round(sorted_lat[p95_idx], 1),
        "n_cases": float(len(CASES)),
    }
    print(out)
    return out


def run_e2e_latency_smoke() -> dict[str, float]:
    """One plain RAG answer; broadband + OpenAI latency varies — use as a smoke check."""
    from rag import answer_with_rag

    t0 = time.perf_counter()
    _ = answer_with_rag("What is the domestic meal cap?", history=None)
    elapsed_s = time.perf_counter() - t0
    out = {
        "e2e_plain_rag_s": round(elapsed_s, 2),
        "target_under_s": TARGET_E2E_ANSWER_S,
    }
    print(out)
    return out


def _check_targets(
    retrieval: dict[str, float],
    *,
    e2e: dict[str, float] | None,
    strict: bool,
) -> list[str]:
    """Return list of failed target messages (empty if all pass)."""
    failed: list[str] = []
    prec = retrieval["precision_at_3"]
    p50 = retrieval["p50_retrieval_ms"]

    if prec < TARGET_PRECISION_AT_3:
        msg = (
            f"precision_at_3 {prec} < target {TARGET_PRECISION_AT_3} "
            f"(re-run ingest after corpus changes; embeddings may vary)"
        )
        failed.append(msg)
        if not strict:
            print(f"warning: {msg}", file=sys.stderr)

    if p50 >= TARGET_P50_RETRIEVAL_MS:
        msg = f"p50_retrieval_ms {p50} >= target {TARGET_P50_RETRIEVAL_MS} ms (local, cold cache may affect)"
        failed.append(msg)
        if not strict:
            print(f"warning: {msg}", file=sys.stderr)

    if e2e is not None and e2e["e2e_plain_rag_s"] >= TARGET_E2E_ANSWER_S:
        msg = (
            f"e2e_plain_rag_s {e2e['e2e_plain_rag_s']} >= target {TARGET_E2E_ANSWER_S} s "
            "(network + API; optional check)"
        )
        failed.append(msg)
        if not strict:
            print(f"warning: {msg}", file=sys.stderr)

    if strict and failed:
        for m in failed:
            print(m, file=sys.stderr)
        raise SystemExit(1)

    return failed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PolicyPilot: calculator checks and retrieval eval vs demo targets",
    )
    parser.add_argument(
        "--calculator-only",
        action="store_true",
        help="Run only local calculator assertions (no OpenAI / FAISS).",
    )
    parser.add_argument(
        "--strict-targets",
        action="store_true",
        help=f"Exit non-zero if precision@3 < {TARGET_PRECISION_AT_3} or p50 retrieval >= {TARGET_P50_RETRIEVAL_MS} ms (and e2e if --e2e).",
    )
    parser.add_argument(
        "--e2e-latency",
        action="store_true",
        help="Also measure one plain-RAG end-to-end answer time (target < 4s on typical broadband).",
    )
    args = parser.parse_args()

    _test_calculator()
    if args.calculator_only:
        return 0

    retrieval = run_retrieval_eval()
    e2e: dict[str, float] | None = None
    if args.e2e_latency:
        e2e = run_e2e_latency_smoke()

    _check_targets(retrieval, e2e=e2e, strict=args.strict_targets)

    print(
        "targets:",
        {
            "precision_at_3_min": TARGET_PRECISION_AT_3,
            "p50_retrieval_ms_max": TARGET_P50_RETRIEVAL_MS,
            "e2e_answer_s_max": TARGET_E2E_ANSWER_S,
        },
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as e:
        print(f"eval failed: {e}", file=sys.stderr)
        raise SystemExit(1) from e
