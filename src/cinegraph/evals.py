"""Evaluation for the three-agent pipeline — locally, or through LangSmith.

Most LLM evals reduce to "ask a model whether the answer was good", which is
expensive and vague. This pipeline can do better, because most of what we care
about is *checkable*:

  * every number in the answer must exist in the rows the critic was handed
  * the stores must be touched in the order pgvector → Neo4j → Postgres
  * agent 2 must make no model call at all
  * a stated year filter must actually hold in the picks
  * gibberish must reach `give_up`, not a confident recommendation

Only the last evaluator (`answers_the_mood`) needs a judge, and even that one
gets the honest facts to check against.

    python -m cinegraph.evals local              # no account needed
    python -m cinegraph.evals langsmith          # upload + run an experiment
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

from rich.table import Table

from .db import SCHEMA
from .ui import console

DATASET_NAME = "cinegraph-agents"


# --------------------------------------------------------------------------
# the dataset
# --------------------------------------------------------------------------


@dataclass
class Case:
    """One query plus what must be true of the run it produces."""

    query: str
    kind: str
    expect_gate: bool = False           # must end in give_up
    # A relevance SET, not one gold answer. Retrieval is graded on whether it
    # found something relevant, and for a mood there is rarely one right film:
    # "lonely robot in a wasteland" is answered as well by Moon or Blade Runner
    # as by WALL-E. Scoring against a single title measures the fixture, not
    # the retriever.
    expect_seed_any: list[str] = field(default_factory=list)
    expect_min_year: int | None = None  # every pick must be >= this year
    note: str = ""


CASES: list[Case] = [
    # --- semantic resolution: can a mood find the right film? ---------------
    Case("dreamlike film about memory", "semantic",
         expect_seed_any=["Eternal Sunshine", "Memento", "Paprika", "Donnie Darko"],
         note="the canonical pgvector win — none of these words are in the title"),
    Case("lonely robot in a wasteland", "semantic",
         expect_seed_any=["WALL", "Blade Runner", "A.I.", "Moon", "Silent Running"],
         note="agent 1 rewrites this into mood_text first, so the neighbourhood "
              "differs from what `compare` returns on the raw string"),
    Case("a heist inside someone's dreams", "semantic",
         expect_seed_any=["Inception", "Paprika", "Matrix"],
         note="describes the plot without naming the film"),

    # --- named titles: exact match must beat fuzzy --------------------------
    Case("something like The Matrix", "named",
         expect_seed_any=["Matrix"],
         note="an explicitly named film must be resolved by title, not by mood"),
    Case("films like Toy Story", "named",
         expect_seed_any=["Toy Story"]),

    # --- hard filters: a stated constraint must actually hold ---------------
    Case("mind-bending thrillers made in 2000 or later", "filter",
         expect_min_year=2000,
         note="year is a range predicate — embeddings alone would leak 1999"),

    # --- the gate: nonsense must not produce confident output ---------------
    Case("asdfgh qwerty zxcvbn", "gate", expect_gate=True,
         note="cosine always returns neighbours, so this must be caught upstream"),
    Case("ppppp vvvvv xxxxx", "gate", expect_gate=True),
    Case("", "gate", expect_gate=True, note="empty input"),
]


# --------------------------------------------------------------------------
# evaluators — each returns (key, score 0..1, comment)
# --------------------------------------------------------------------------

Result = tuple[str, float, str]

# "4.27★ from 218 ratings"  ->  captures 4.27 and 218
#
# Deliberately not just ★. The prompt asks for that glyph, but an evaluator
# that only recognises the format the model USUALLY produces is an evaluator a
# drifting model walks straight past: "9.99* " and "9.99 stars" both carried an
# invented rating through this check until they were added here. The rating
# COUNT was still caught, which is exactly how the gap was noticed — one half
# of the same sentence failing while the other passed.
STAR_RE = re.compile(r"(\d+\.\d+)\s*(?:★|\*|/\s*5\b|stars?\b)", re.IGNORECASE)
COUNT_RE = re.compile(r"(\d[\d,]*)\s+ratings")
YEAR_RE = re.compile(r"\((\d{4})\)")


def no_invented_numbers(case: Case, state: dict) -> Result:
    """Every star rating and rating count in the answer must be one we supplied.

    The critic's prompt says "never invent a number". This is the evaluator
    that actually holds it to that, and it needs no judge — the ground truth is
    `state["scored"]`, the exact rows handed to the model.
    """
    final = state.get("final") or ""
    scored = state.get("scored") or []
    if not scored:
        return ("no_invented_numbers", 1.0, "no candidates — nothing to invent")

    ok_stars = {f"{r['avg_stars']:.2f}" for r in scored}
    ok_counts = {str(r["n_ratings"]) for r in scored}

    bad: list[str] = []
    for value in STAR_RE.findall(final):
        if f"{float(value):.2f}" not in ok_stars:
            bad.append(f"{value}★")
    for value in COUNT_RE.findall(final):
        if value.replace(",", "") not in ok_counts:
            bad.append(f"{value} ratings")

    if bad:
        return ("no_invented_numbers", 0.0, f"not in the candidate rows: {', '.join(bad)}")
    return ("no_invented_numbers", 1.0, "every figure traced back to a row")


def store_order(case: Case, state: dict) -> Result:
    """The trace must show pgvector, then Neo4j, then Postgres."""
    trace = " | ".join(state.get("trace") or [])
    if case.expect_gate:
        return ("store_order", 1.0, "gated before traversal — order not applicable")

    positions = [
        ("pgvector", trace.find("[pgvector]")),
        ("neo4j", trace.find("[neo4j]")),
        ("postgres", trace.rfind("[postgres]")),
    ]
    missing = [name for name, pos in positions if pos < 0]
    if missing:
        return ("store_order", 0.0, f"never touched: {', '.join(missing)}")

    order = [pos for _, pos in positions]
    if order != sorted(order):
        return ("store_order", 0.0, f"out of order: {positions}")
    return ("store_order", 1.0, "pgvector -> neo4j -> postgres")


def recommender_makes_no_llm_call(case: Case, state: dict) -> Result:
    """Agent 2 is pure traversal. If it ever starts calling a model, that is a
    cost regression worth failing a build over."""
    trace = state.get("trace") or []
    idx = [i for i, line in enumerate(trace) if line.startswith("[neo4j]")]
    if not idx:
        return ("recommender_no_llm", 1.0, "traversal not reached")
    between = trace[idx[0] : idx[-1] + 1]
    offenders = [line for line in between if line.startswith("[llm]")]
    if offenders:
        return ("recommender_no_llm", 0.0, f"model called during traversal: {offenders}")
    return ("recommender_no_llm", 1.0, "no model call during traversal")


def gate_behaviour(case: Case, state: dict) -> Result:
    """Gibberish must reach give_up; a real request must not."""
    gated = not state.get("seeds")
    if case.expect_gate and not gated:
        return ("gate", 0.0, "nonsense produced confident recommendations")
    if not case.expect_gate and gated:
        return ("gate", 0.0, "a valid request was refused")
    return ("gate", 1.0, "gated" if gated else "proceeded")


def seed_relevance(case: Case, state: dict) -> Result:
    """At least one seed must come from the relevance set for this query."""
    if not case.expect_seed_any:
        return ("seed_relevance", 1.0, "no seed expectation")
    titles = [s.get("title", "") for s in (state.get("seeds") or [])]
    hits = [
        want for want in case.expect_seed_any
        if any(want.lower() in t.lower() for t in titles)
    ]
    if hits:
        return ("seed_relevance", 1.0, f"matched {hits} in {titles}")
    return (
        "seed_relevance",
        0.0,
        f"none of {case.expect_seed_any} in seeds {titles}",
    )


def hard_filter_respected(case: Case, state: dict) -> Result:
    """A stated year constraint must hold in the text that reaches the user."""
    if case.expect_min_year is None:
        return ("hard_filter", 1.0, "no filter expectation")
    years = [int(y) for y in YEAR_RE.findall(state.get("final") or "")]
    if not years:
        return ("hard_filter", 0.0, "no years in the answer to check")
    leaks = [y for y in years if y < case.expect_min_year]
    if leaks:
        return ("hard_filter", 0.0, f"leaked years before {case.expect_min_year}: {leaks}")
    return ("hard_filter", 1.0, f"all {len(years)} picks >= {case.expect_min_year}")


def min_ratings_floor(case: Case, state: dict) -> Result:
    """Nothing under 50 ratings should survive into the scored set."""
    scored = state.get("scored") or []
    thin = [r["title"] for r in scored if r["n_ratings"] < 50]
    if thin:
        return ("min_ratings_floor", 0.0, f"under 50 ratings: {thin}")
    return ("min_ratings_floor", 1.0, f"{len(scored)} candidates, all >= 50 ratings")


EVALUATORS: list[Callable[[Case, dict], Result]] = [
    gate_behaviour,
    seed_relevance,
    store_order,
    recommender_makes_no_llm_call,
    no_invented_numbers,
    hard_filter_respected,
    min_ratings_floor,
]


# --------------------------------------------------------------------------
# evaluating REAL traffic, from the ledger, for free
#
# run_local() below re-runs 9 fixed cases through the pipeline. That answers
# "did I break something", but it costs two model calls per case and it only
# ever sees queries somebody wrote in advance.
#
# Everything the evaluators read — final, trace, seeds, scored — is already in
# the episode ledger, written on every real run. So the same evaluators can be
# pointed at what users actually asked, with NO model calls and no quota. The
# verdict is then attached to that run's Langfuse trace, which is what turns the
# tracing UI into an eval loop rather than a viewer.
# --------------------------------------------------------------------------


# Two of the seven need a fixture's intent and are therefore meaningless here:
#   gate_behaviour   needs to know whether THIS query deserved a refusal
#   seed_relevance   needs a relevance set for THIS query
# Scoring them against real traffic would produce confident noise, so they are
# left out rather than allowed to pass trivially and inflate the average.
LEDGER_EVALUATORS: list[Callable[[Case, dict], Result]] = [
    store_order,
    recommender_makes_no_llm_call,
    no_invented_numbers,
    hard_filter_respected,
    min_ratings_floor,
]


def _state_from_episode(cur, row: dict) -> dict:
    """Rebuild the shape the evaluators expect from what the ledger stored."""
    cur.execute(
        f"select title, similarity from {SCHEMA}.episode_seeds where episode_id = %s",
        (row["id"],),
    )
    seeds = [{"title": r["title"], "similarity": r["similarity"]} for r in cur.fetchall()]

    # `survived` is the set the critic was actually handed — the same rows
    # no_invented_numbers checks the answer's figures against
    cur.execute(
        f"""select title, avg_stars, n_ratings
            from {SCHEMA}.episode_candidates
            where episode_id = %s and survived""",
        (row["id"],),
    )
    scored = [
        {
            "title": r["title"],
            "avg_stars": float(r["avg_stars"] or 0.0),
            "n_ratings": int(r["n_ratings"] or 0),
        }
        for r in cur.fetchall()
    ]
    return {
        "final": row.get("final") or "",
        "trace": row.get("trace") or [],
        "seeds": seeds,
        "scored": scored,
        "hard_filters": row.get("hard_filters") or {},
    }


def _case_from_episode(row: dict) -> Case:
    """A Case whose only expectation comes from the run's OWN stated filters.

    This is stronger than a fixture, not weaker: `hard_filter_respected` ends up
    checking the critic against the constraint the critic itself extracted. If
    it said min_year 2006 and then printed a 1994 film, that is a contradiction
    no hand-written expectation was needed to catch.
    """
    filters = row.get("hard_filters") or {}
    return Case(
        query=row.get("query") or "",
        kind="ledger",
        expect_min_year=filters.get("min_year"),
        note=f"episode #{row['id']}",
    )


@dataclass
class LedgerVerdict:
    episode_id: int
    trace_id: str | None
    query: str
    results: list[Result]
    pushed: int = 0

    @property
    def failed(self) -> list[Result]:
        return [r for r in self.results if r[1] < 1.0]

    @property
    def score(self) -> float:
        return sum(r[1] for r in self.results) / len(self.results) if self.results else 0.0


def score_ledger(limit: int = 25, push: bool = True,
                 only_failures: bool = False) -> list[LedgerVerdict]:
    """Evaluate the most recent real runs and write the verdicts to Langfuse."""
    from .db import connect

    verdicts: list[LedgerVerdict] = []
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            f"""select id, thread_id, query, final, trace, hard_filters, trace_id
                from {SCHEMA}.episodes
                order by id desc limit %s""",
            (limit,),
        )
        rows = cur.fetchall()
        for row in rows:
            state = _state_from_episode(cur, row)
            case = _case_from_episode(row)
            results = [ev(case, state) for ev in LEDGER_EVALUATORS]
            verdicts.append(
                LedgerVerdict(row["id"], row.get("trace_id"), row.get("query") or "", results)
            )

    if push:
        from . import observability

        for verdict in verdicts:
            if not verdict.trace_id:
                continue  # ran before trace ids were recorded — nothing to attach to
            for name, value, comment in verdict.results:
                if observability.score(verdict.trace_id, name, value, comment,
                                       data_type="NUMERIC"):
                    verdict.pushed += 1
        observability.flush()

    if only_failures:
        return [v for v in verdicts if v.failed]
    return verdicts


# --------------------------------------------------------------------------
# local runner — no LangSmith account required
# --------------------------------------------------------------------------


@dataclass
class CaseReport:
    case: Case
    results: list[Result] = field(default_factory=list)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(score >= 1.0 for _, score, _ in self.results)


def run_local(only: str | None = None) -> list[CaseReport]:
    from .agents import run_once

    cases = [c for c in CASES if not only or c.kind == only]
    reports: list[CaseReport] = []

    for i, case in enumerate(cases, 1):
        console.print(f"[dim]{i}/{len(cases)}[/dim] {case.query!r} [dim]({case.kind})[/dim]")
        report = CaseReport(case=case)
        try:
            state = run_once(case.query)
            report.results = [ev(case, state) for ev in EVALUATORS]
        except Exception as exc:  # noqa: BLE001
            report.error = f"{type(exc).__name__}: {exc}"
        reports.append(report)

    _print_report(reports)
    return reports


def write_json_report(reports: list[CaseReport], path: str) -> None:
    """Machine-readable twin of `_print_report`, for the CI eval gate.

    Written to a file rather than stdout on purpose: the rich table already
    owns stdout, and mixing the two would give the gate unparseable JSON.
    """
    passed = sum(1 for r in reports if r.passed)
    payload = {
        "total": len(reports),
        "passed": passed,
        "pass_rate": passed / len(reports) if reports else 0.0,
        "cases": [
            {
                "query": r.case.query,
                "kind": r.case.kind,
                "passed": r.passed,
                "error": r.error,
                "results": [
                    {"evaluator": key, "score": score, "comment": comment}
                    for key, score, comment in r.results
                ],
            }
            for r in reports
        ],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    console.print(f"[dim]json report -> {path}[/dim]")


def _print_report(reports: list[CaseReport]) -> None:
    keys = [ev.__name__ for ev in EVALUATORS]
    short = {
        "gate_behaviour": "gate",
        "seed_relevance": "seed",
        "store_order": "order",
        "recommender_makes_no_llm_call": "no-llm",
        "no_invented_numbers": "numbers",
        "hard_filter_respected": "filter",
        "min_ratings_floor": "floor",
    }

    table = Table(box=None, header_style="dim", title="evaluation", title_justify="left")
    table.add_column("query", overflow="fold", max_width=34)
    for key in keys:
        table.add_column(short.get(key, key), justify="center")

    for report in reports:
        if report.error:
            table.add_row(report.case.query or "(empty)", *["[red]ERR[/red]"] * len(keys))
            continue
        cells = []
        for _, score, _ in report.results:
            cells.append("[green]OK[/green]" if score >= 1.0 else "[red]FAIL[/red]")
        table.add_row(report.case.query or "(empty)", *cells)

    console.print()
    console.print(table)

    failures = [r for r in reports if not r.passed]
    console.print()
    if not failures:
        console.print(f"[green]all {len(reports)} cases passed[/green]")
        return

    console.print(f"[red]{len(failures)} of {len(reports)} cases failed[/red]\n")
    for report in failures:
        console.print(f"[bold]{report.case.query or '(empty)'}[/bold]")
        if report.error:
            console.print(f"  [red]{report.error}[/red]")
        for key, score, comment in report.results:
            if score < 1.0:
                console.print(f"  [red]{key}[/red]: {comment}")
        console.print()


# --------------------------------------------------------------------------
# LangSmith runner
# --------------------------------------------------------------------------


def _require_langsmith() -> None:
    if not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError(
            "LANGSMITH_API_KEY is not set. Add it to .env, along with\n"
            "  LANGSMITH_TRACING=true\n"
            "  LANGSMITH_PROJECT=cinegraph"
        )


def sync_dataset() -> Any:
    """Create or refresh the LangSmith dataset from CASES."""
    _require_langsmith()
    from langsmith import Client

    client = Client()
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
        existing = {e.inputs.get("query") for e in client.list_examples(dataset_id=dataset.id)}
    else:
        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
            description="CineGraph three-agent pipeline: retrieval, gating and honesty checks",
        )
        existing = set()

    added = 0
    for case in CASES:
        if case.query in existing:
            continue
        client.create_example(
            dataset_id=dataset.id,
            inputs={"query": case.query},
            outputs={
                "kind": case.kind,
                "expect_gate": case.expect_gate,
                "expect_seed_any": case.expect_seed_any,
                "expect_min_year": case.expect_min_year,
            },
        )
        added += 1

    console.print(f"dataset [bold]{DATASET_NAME}[/bold]: {added} example(s) added, "
                  f"{len(existing)} already present")
    return dataset


def _case_from_example(inputs: dict, reference: dict | None) -> Case:
    reference = reference or {}
    return Case(
        query=inputs.get("query", ""),
        kind=reference.get("kind", "unknown"),
        expect_gate=bool(reference.get("expect_gate")),
        expect_seed_any=reference.get("expect_seed_any") or [],
        expect_min_year=reference.get("expect_min_year"),
    )


def run_langsmith() -> Any:
    """Upload the dataset and run every evaluator as a LangSmith experiment."""
    _require_langsmith()
    from langsmith import evaluate

    sync_dataset()
    from .agents import run_once

    def target(inputs: dict) -> dict:
        state = run_once(inputs.get("query", ""))
        return {
            "final": state.get("final", ""),
            "seeds": state.get("seeds", []),
            "scored": state.get("scored", []),
            "trace": state.get("trace", []),
        }

    def _wrap(fn: Callable[[Case, dict], Result]):
        def evaluator(run, example):  # noqa: ANN001 — LangSmith's run/example pair
            case = _case_from_example(example.inputs or {}, example.outputs)
            key, score, comment = fn(case, run.outputs or {})
            return {"key": key, "score": score, "comment": comment}

        evaluator.__name__ = fn.__name__
        return evaluator

    results = evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[_wrap(fn) for fn in EVALUATORS],
        experiment_prefix="cinegraph",
        metadata={"pipeline": "interpreter->recommender->critic"},
    )
    console.print("\n[green]experiment submitted[/green] — open it at smith.langchain.com")
    return results


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cinegraph.evals")
    parser.add_argument("mode", nargs="?", default="local",
                        choices=["local", "langsmith", "sync"])
    parser.add_argument("--kind", choices=sorted({c.kind for c in CASES}),
                        help="run only one category of case")
    parser.add_argument("--json", metavar="PATH",
                        help="also write a machine-readable report for the CI eval gate")
    args = parser.parse_args(argv)

    if args.mode == "local":
        reports = run_local(only=args.kind)
        if args.json:
            write_json_report(reports, args.json)
        return 0 if all(r.passed for r in reports) else 1
    if args.mode == "sync":
        sync_dataset()
        return 0
    run_langsmith()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
