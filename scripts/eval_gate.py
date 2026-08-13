"""Compare an eval run against the committed baseline and fail on regression.

For an AI system this is the gate that matters more than unit tests. Nothing in
tests/ will notice the pipeline still running fine while its recommendations
quietly get worse. `evals-baseline.json` is the contract: pass rate may not drop
by more than --max-drop, and a case that passed on main may not start failing.

    python scripts/eval_gate.py evals.json --baseline evals-baseline.json

To accept a new baseline deliberately (e.g. you added harder cases):

    cp evals.json evals-baseline.json && git commit evals-baseline.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_summary(body: str) -> None:
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(body)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("current", help="evals.json from `cinegraph eval local --json`")
    ap.add_argument("--baseline", default="evals-baseline.json")
    ap.add_argument(
        "--max-drop",
        type=float,
        default=0.05,
        help="allowed fall in pass rate, as a fraction (0.05 = 5 points)",
    )
    ap.add_argument("--advisory", action="store_true")
    args = ap.parse_args()

    current = load(args.current)

    if not os.path.exists(args.baseline):
        print(f"::warning::no baseline at {args.baseline} - recording this run as the first one")
        with open(args.baseline, "w", encoding="utf-8") as fh:
            json.dump(current, fh, indent=2)
        return 0

    baseline = load(args.baseline)
    now, before = current["pass_rate"], baseline["pass_rate"]
    drop = before - now

    # A case that used to pass and now fails is a regression even when the
    # overall rate holds, because a newly added easy case can mask it.
    was = {c["query"]: c["passed"] for c in baseline["cases"]}
    broke = [c for c in current["cases"] if was.get(c["query"]) and not c["passed"]]

    lines = [
        "### Eval gate\n\n",
        (
            f"**Pass rate {now:.1%}** (baseline {before:.1%}, "
            f"delta {now - before:+.1%}) — {current['passed']}/{current['total']} cases\n\n"
        ),
    ]

    for case in broke:
        reason = case["error"] or ", ".join(
            r["evaluator"] for r in case["results"] if r["score"] < 1.0
        )
        print(f"::error::regression - {case['query']!r} now fails: {reason}")
        lines.append(f"- :x: `{case['query']}` — {reason}\n")

    failed = False
    if broke:
        print(f"::error::FAIL - {len(broke)} case(s) that passed on baseline now fail")
        failed = True
    elif drop > args.max_drop:
        print(f"::error::FAIL - pass rate fell {drop:.1%}, limit is {args.max_drop:.1%}")
        failed = True
    else:
        print(f"PASS - pass rate {now:.1%} vs baseline {before:.1%}")

    lines.append(f"\n**Verdict: {'FAIL' if failed else 'PASS'}**\n")
    write_summary("".join(lines))

    if failed and args.advisory:
        print("::notice::advisory mode - not blocking")
        return 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
