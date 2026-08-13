"""Reading our own traces back out of Langfuse.

WHY THIS EXISTS
    observability.py is the write side: it opens spans so the work this project
    does through psycopg and the neo4j driver becomes visible at all. This is
    the read side. Staring at a flame graph in a browser tells you about ONE
    run; a latency question is about the distribution across many.

THE MEASUREMENT THAT MATTERS MOST
    Not p95 of any single stage — the UNACCOUNTED time. A span's own latency
    minus the latency of its children is time spent inside that node that no
    instrumentation explains. That is precisely the bug that made span() get
    written: `interpreter` reported 15.9s while its only visible child took
    2.5s, so thirteen seconds of real work had no name. `gaps()` finds that
    automatically instead of waiting for somebody to notice it again.

    Unaccounted time is where the next optimisation is, and it is invisible in
    every per-stage average.

WHAT IT CANNOT TELL YOU
    Only what was traced. A run that died before observability.flush() never
    arrives, so a crash loop looks like silence rather than errors — check the
    episode ledger against the trace count when the two should agree.

    uv run python -m cinegraph.traces              # latency by stage
    uv run python -m cinegraph.traces --gaps       # uninstrumented time
    uv run python -m cinegraph.traces --errors     # anything not level=DEFAULT
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict

from rich.table import Table

# imported for its side effect: config calls load_dotenv(), and without it the
# LANGFUSE_* keys this module reads straight from the environment are absent
from .config import settings  # noqa: F401
from .ui import console

PAGE = 100


def _auth() -> tuple[str, str]:
    host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/")
    pk, sk = os.getenv("LANGFUSE_PUBLIC_KEY"), os.getenv("LANGFUSE_SECRET_KEY")
    if not (pk and sk):
        raise SystemExit("LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY not set in .env")
    return host, base64.b64encode(f"{pk}:{sk}".encode()).decode()


def _get(path: str, **params) -> dict:
    host, token = _auth()
    qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    req = urllib.request.Request(f"{host}{path}?{qs}",
                                 headers={"Authorization": f"Basic {token}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"langfuse {e.code}: {e.read().decode()[:200]}") from e


def _all(path: str, want: int, **params) -> list[dict]:
    """Page until we have `want` rows or the server runs out."""
    out: list[dict] = []
    page = 1
    while len(out) < want:
        body = _get(path, limit=min(PAGE, want - len(out)), page=page, **params)
        rows = body.get("data") or []
        if not rows:
            break
        out += rows
        if len(rows) < PAGE:
            break
        page += 1
    return out


def observations(limit: int = 500, **params) -> list[dict]:
    return _all("/api/public/observations", limit, **params)


def traces(limit: int = 200, **params) -> list[dict]:
    return _all("/api/public/traces", limit, **params)


def _pct(values: list[float], q: float) -> float:
    """Nearest-rank percentile — no interpolation.

    With a handful of samples an interpolated p95 invents a number that never
    happened. Nearest-rank always returns a latency something actually took.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q * len(ordered)) - 1))
    return ordered[idx]


# --------------------------------------------------------------------------
# by stage
# --------------------------------------------------------------------------


def by_stage(limit: int = 500) -> list[dict]:
    rows = observations(limit)
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for o in rows:
        lat = o.get("latency")
        if lat is None:
            continue
        buckets[(o.get("name") or "?", o.get("type") or "?")].append(float(lat))

    stats = []
    for (name, kind), lats in buckets.items():
        stats.append({
            "stage": name,
            "type": kind,
            "n": len(lats),
            "p50": _pct(lats, 0.50),
            "p95": _pct(lats, 0.95),
            "max": max(lats),
            "total": sum(lats),
        })
    return sorted(stats, key=lambda r: -r["total"])


# --------------------------------------------------------------------------
# the unaccounted time
# --------------------------------------------------------------------------


def gaps(limit: int = 500) -> list[dict]:
    """Self time per span: its own latency minus the sum of its children.

    A large self time on a node that is supposed to be a thin coordinator means
    real work is happening somewhere nothing measures.
    """
    rows = observations(limit)
    kids: dict[str, list[dict]] = defaultdict(list)
    for o in rows:
        if o.get("parentObservationId"):
            kids[o["parentObservationId"]].append(o)

    out = []
    for o in rows:
        lat = o.get("latency")
        if lat is None:
            continue
        child_total = sum(float(c.get("latency") or 0) for c in kids.get(o["id"], []))
        self_time = float(lat) - child_total
        out.append({
            "stage": o.get("name") or "?",
            "latency": float(lat),
            "children": len(kids.get(o["id"], [])),
            "child_time": child_total,
            "self": self_time,
            # a coordinator with no children explains nothing about itself
            "share": (self_time / float(lat)) if lat else 0.0,
        })

    merged: dict[str, list[dict]] = defaultdict(list)
    for r in out:
        merged[r["stage"]].append(r)
    summary = []
    for stage, rs in merged.items():
        summary.append({
            "stage": stage,
            "n": len(rs),
            "avg_latency": statistics.fmean(r["latency"] for r in rs),
            "avg_self": statistics.fmean(r["self"] for r in rs),
            "avg_children": statistics.fmean(r["children"] for r in rs),
            "unaccounted": statistics.fmean(r["share"] for r in rs),
        })
    return sorted(summary, key=lambda r: -r["avg_self"])


def errors(limit: int = 500) -> list[dict]:
    """Anything Langfuse did not mark DEFAULT — plus traces with no output."""
    bad = [o for o in observations(limit)
           if (o.get("level") or "DEFAULT") != "DEFAULT"]
    return sorted(bad, key=lambda o: o.get("startTime") or "", reverse=True)


def per_turn(limit: int = 200) -> list[dict]:
    rows = traces(limit)
    out = []
    for t in rows:
        if t.get("name") != "cinegraph.ask" and t.get("name") != "cinegraph.turn":
            continue
        q = t.get("input")
        if isinstance(q, dict):
            q = q.get("query")
        out.append({
            "session": t.get("sessionId") or "-",
            "latency": float(t.get("latency") or 0),
            "query": str(q or "")[:46],
            "when": (t.get("createdAt") or "")[:19].replace("T", " "),
        })
    return sorted(out, key=lambda r: -r["latency"])


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m cinegraph.traces")
    p.add_argument("--limit", type=int, default=500, help="observations to pull")
    p.add_argument("--gaps", action="store_true", help="uninstrumented time per stage")
    p.add_argument("--errors", action="store_true", help="observations not level=DEFAULT")
    p.add_argument("--turns", action="store_true", help="slowest whole turns")
    args = p.parse_args(argv)

    if args.errors:
        bad = errors(args.limit)
        if not bad:
            console.print("[green]no observations above level=DEFAULT[/green]")
            return 0
        t = Table(box=None, header_style="dim")
        for c in ("when", "level", "stage", "message"):
            t.add_column(c, overflow="fold")
        for o in bad[:40]:
            t.add_row((o.get("startTime") or "")[:19].replace("T", " "),
                      o.get("level", ""), o.get("name", ""),
                      str(o.get("statusMessage") or "")[:70])
        console.print(t)
        return 0

    if args.turns:
        t = Table(box=None, header_style="dim", title="slowest turns")
        for c, j in (("when", "left"), ("session", "left"), ("secs", "right"), ("query", "left")):
            t.add_column(c, justify=j, overflow="fold")
        for r in per_turn()[:25]:
            t.add_row(r["when"], r["session"], f"{r['latency']:.2f}", r["query"])
        console.print(t)
        return 0

    if args.gaps:
        t = Table(box=None, header_style="dim",
                  title="self time — latency this stage does NOT explain")
        for c in ("stage", "n", "avg latency", "avg self", "kids", "unaccounted"):
            t.add_column(c, justify="right" if c != "stage" else "left")
        for r in gaps(args.limit):
            share = r["unaccounted"]
            colour = "red" if share > 0.75 and r["avg_self"] > 1 else (
                "yellow" if share > 0.5 and r["avg_self"] > 1 else "dim")
            t.add_row(r["stage"], str(r["n"]), f"{r['avg_latency']:.2f}s",
                      f"[{colour}]{r['avg_self']:.2f}s[/{colour}]",
                      f"{r['avg_children']:.1f}",
                      f"[{colour}]{share * 100:.0f}%[/{colour}]")
        console.print(t)
        console.print("\n[dim]high self time + few children = real work nothing "
                      "measures. That is where to add a span().[/dim]")
        return 0

    stats = by_stage(args.limit)
    if not stats:
        console.print("[yellow]no observations — has anything run with tracing on?[/yellow]")
        return 0
    t = Table(box=None, header_style="dim", title=f"latency by stage ({args.limit} obs)")
    for c in ("stage", "type", "n", "p50", "p95", "max", "total"):
        t.add_column(c, justify="right" if c not in ("stage", "type") else "left")
    for r in stats:
        t.add_row(r["stage"], r["type"], str(r["n"]),
                  f"{r['p50']:.2f}s", f"{r['p95']:.2f}s",
                  f"{r['max']:.2f}s", f"{r['total']:.1f}s")
    console.print(t)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
