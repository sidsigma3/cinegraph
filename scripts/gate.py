"""Turn agent findings into a score and apply the merge policy.

No model call happens in this file, and that is the point. Given the same
review.json this always produces the same score, so the threshold means
something and the weights can be tuned without touching a prompt.

    score = 100 - sum(weight[severity] * confidence)

Policy:
    any blocker            -> fail
    score < --min-score    -> fail
    score < --review-score -> pass, but a human must approve
    otherwise              -> pass

Usage:
    python scripts/gate.py review.json --min-score 80
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Tune these against what the reviewer actually reports on your code, during
# the two weeks it runs non-blocking. One blocker alone sinks the score; it
# takes two majors plus a minor to get near the line.
WEIGHTS = {"blocker": 40.0, "major": 12.0, "minor": 4.0, "nit": 1.0}

SUMMARY_HEADER = "### Agent review\n\n"


def annotate(findings: list[dict]) -> None:
    """Emit GitHub workflow commands so findings appear inline on the diff."""
    for f in findings:
        level = "error" if f["severity"] in ("blocker", "major") else "warning"
        print(
            f"::{level} file={f['file']},line={f['line']},"
            f"title={f['severity']}/{f['category']}::{f['summary']} "
            f"| {f['failure_scenario']}"
        )


def write_summary(body: str) -> None:
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(body)


def write_outputs(**values: object) -> None:
    """Expose results as step outputs so a caller can branch on them.

    Without this the score is only ever a log line, and a workflow that calls
    this one has no way to read it back.
    """
    path = os.getenv("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        for name, value in values.items():
            fh.write(f"{name}={value}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("review", help="path to review.json from agent_review.py")
    ap.add_argument("--min-score", type=float, default=80.0)
    ap.add_argument(
        "--review-score",
        type=float,
        default=90.0,
        help="between min and this, the PR needs human approval",
    )
    ap.add_argument(
        "--advisory",
        action="store_true",
        help="report but always exit 0 — use this for the first weeks",
    )
    args = ap.parse_args()

    with open(args.review, encoding="utf-8") as fh:
        data = json.load(fh)

    findings: list[dict] = data["findings"]
    penalty = sum(WEIGHTS[f["severity"]] * f["confidence"] for f in findings)
    score = max(0.0, 100.0 - penalty)
    blockers = [f for f in findings if f["severity"] == "blocker"]

    annotate(findings)

    # "Nothing was reviewed" and "reviewed, found nothing" both produce an
    # empty findings list and therefore a score of 100. Rendering them the
    # same way turns a skipped review into a clean bill of health, which is
    # the exact failure this gate exists to prevent. Say which one happened.
    if not data.get("reviewed", True):
        body = (
            f"{SUMMARY_HEADER}**Not reviewed.** No files matching the review "
            "filter changed in this pull request, so no code was sent to the "
            "model. This is *not* a passing score.\n"
        )
        print(body)
        print("::notice::no reviewable change in this PR - the agent did not run")
        write_summary(body)
        write_outputs(score="", findings=0, verdict="not-reviewed")
        return 0

    # Coverage caveats belong in the headline, not in a footnote after it. A
    # reader who stops at "Score 100.0" must not be left believing the whole
    # diff was examined when a lens died or the diff was cut short.
    lens_errors: dict = data.get("lens_errors") or {}
    caveats = []
    if lens_errors:
        caveats.append(f"{', '.join(f'`{n}`' for n in lens_errors)} lens did not run")
    if data.get("truncated"):
        caveats.append("diff truncated")

    headline = f"**Score {score:.1f}** / 100 | threshold {args.min_score:.0f} | "
    if caveats:
        headline = f"**PARTIAL REVIEW** — {'; '.join(caveats)}\n\n" + headline

    lines = [
        SUMMARY_HEADER,
        headline,
        f"{len(findings)} confirmed, {len(data.get('refuted', []))} refuted\n\n",
    ]
    if findings:
        lines.append("| severity | where | what |\n|---|---|---|\n")
        for f in sorted(findings, key=lambda f: WEIGHTS[f["severity"]], reverse=True):
            lines.append(f"| `{f['severity']}` | `{f['file']}:{f['line']}` | {f['summary']} |\n")
    elif caveats:
        lines.append("No confirmed findings *in the parts that were reviewed*.\n")
    else:
        lines.append("No confirmed findings.\n")

    print("".join(lines))

    for name, err in lens_errors.items():
        print(f"::warning::the {name} lens did not run: {err}")
    if data.get("truncated"):
        print("::warning::diff was truncated - the review covered only part of this change")

    failed = False
    if blockers:
        print(f"::error::FAIL - {len(blockers)} blocker-severity finding(s)")
        failed = True
    elif score < args.min_score:
        print(f"::error::FAIL - score {score:.1f} is below the {args.min_score} threshold")
        failed = True
    elif score < args.review_score:
        print(f"::warning::PASS with reservations - score {score:.1f}, human approval required")
    else:
        print(f"PASS - score {score:.1f}, auto-merge eligible")

    verdict = "FAIL" if failed else ("PASS (partial)" if caveats else "PASS")
    lines.append(f"\n**Verdict: {verdict}**\n")
    write_summary("".join(lines))
    write_outputs(
        score=f"{score:.1f}",
        findings=len(findings),
        verdict="fail" if failed else "pass",
    )

    if failed and args.advisory:
        print("::notice::advisory mode - not blocking the merge")
        return 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
