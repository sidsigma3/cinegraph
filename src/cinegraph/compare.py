"""The three-way comparison — the point of the whole project.

    python -m cinegraph.compare "lonely robot in a wasteland"

One query, three stores, three different answers, none of them wrong. They
answer three different questions that sound identical in English:

    Postgres  "which titles contain these characters?"
    pgvector  "which films MEAN something like this?"
    Neo4j     "what did the people who loved this film also love?"

--explain prints the SQL / SQL+vector / Cypher that actually ran, so the three
query shapes can be read side by side.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from typing import Callable

from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from .db import SCHEMA
from .ui import console


@dataclass
class Hit:
    title: str
    score: float | None
    note: str = ""


@dataclass
class BackendResult:
    key: str
    heading: str
    why: str
    hits: list[Hit] = field(default_factory=list)
    language: str = "sql"
    query: str = ""
    params: str = ""
    error: str | None = None


# --------------------------------------------------------------------------
# backend 1 — Postgres ILIKE
# --------------------------------------------------------------------------

POSTGRES_SQL = f"""
select m.title,
       m.year,
       count(r.movie_id)         as n_ratings,
       coalesce(avg(r.stars), 0) as avg_stars
from {SCHEMA}.movies m
left join {SCHEMA}.ratings r using (movie_id)
where m.title ilike %(pattern)s
group by m.movie_id, m.title, m.year
order by count(r.movie_id) desc, m.title
limit %(limit)s
"""


def postgres_backend(query: str, limit: int = 10) -> BackendResult:
    from .db import connect

    result = BackendResult(
        key="postgres",
        heading="POSTGRES (ILIKE)",
        why="Literal substring match on the title. Fast, exact, and completely blind to meaning.",
        language="sql",
        query=POSTGRES_SQL.strip(),
        params=f"pattern = %{query}%   limit = {limit}",
    )
    try:
        with connect() as conn, conn.cursor() as cur:
            cur.execute(POSTGRES_SQL, {"pattern": f"%{query}%", "limit": limit})
            for row in cur.fetchall():
                year = f" ({row['year']})" if row["year"] else ""
                note = (
                    f"{row['avg_stars']:.2f}★ from {row['n_ratings']} ratings"
                    if row["n_ratings"]
                    else "no ratings"
                )
                result.hits.append(Hit(f"{row['title']}{year}", None, note))
    except Exception as exc:  # noqa: BLE001 — one dead backend shouldn't kill the rest
        result.error = f"{type(exc).__name__}: {exc}"
    return result


# --------------------------------------------------------------------------
# backend 2 — pgvector cosine
# --------------------------------------------------------------------------

VECTOR_SQL = f"""
select m.title,
       m.year,
       1 - (v.embedding <=> %(vec)s::vector) as similarity,
       v.content
from {SCHEMA}.movie_vectors v
join {SCHEMA}.movies m using (movie_id)
order by v.embedding <=> %(vec)s::vector
limit %(limit)s
"""


def vector_backend(query: str, limit: int = 10) -> BackendResult:
    from .db import connect
    from .embed import embed_query, to_pgvector

    result = BackendResult(
        key="vector",
        heading="PGVECTOR (cosine)",
        why="Nearest neighbours in embedding space — finds films whose text never "
        "contains the query words.",
        language="sql",
        query=VECTOR_SQL.strip(),
        params=f"vec = <768-dim unit vector of {query!r}>   limit = {limit}",
    )
    try:
        vec = to_pgvector(embed_query(query))
        with connect() as conn, conn.cursor() as cur:
            cur.execute(VECTOR_SQL, {"vec": vec, "limit": limit})
            for row in cur.fetchall():
                year = f" ({row['year']})" if row["year"] else ""
                snippet = (row["content"] or "")[:70]
                result.hits.append(
                    Hit(f"{row['title']}{year}", float(row["similarity"]), snippet)
                )
    except Exception as exc:  # noqa: BLE001
        result.error = f"{type(exc).__name__}: {exc}"
    return result


# --------------------------------------------------------------------------
# backend 3 — Neo4j traversal
# --------------------------------------------------------------------------

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "for", "with", "about", "like",
    "movies", "movie", "films", "film", "something", "that", "this", "of",
    "in", "on", "to", "well", "rated", "good", "best",
}


def graph_backend(query: str, limit: int = 10) -> BackendResult:
    from . import graph as g

    result = BackendResult(
        key="graph",
        heading="NEO4J (2-hop traversal)",
        why="Ignores what the film is *about* entirely — follows who rated what.",
        language="cypher",
    )
    try:
        seed = g.resolve_title(query)
        if seed:
            result.query = g.ALSO_LIKED_CYPHER.strip()
            result.params = f"movie_id = {seed['movie_id']}  ({seed['title']})  min_stars = 4.5"
            result.why = (
                f"Seeded on '{seed['title']}', then two hops: fans who gave it 4.5★+, "
                "and what else they gave 4.5★+."
            )
            hits = g.also_liked_ids([seed["movie_id"]], limit=limit)[seed["movie_id"]]
            for row in hits:
                year = f" ({row['year']})" if row["year"] else ""
                result.hits.append(
                    Hit(f"{row['title']}{year}", float(row["shared_fans"]),
                        f"{row['shared_fans']} shared fans")
                )
            return result

        terms = [t for t in re.findall(r"[a-z\-]+", query.lower()) if t not in STOPWORDS]
        result.query = g.GENRE_FALLBACK_CYPHER.strip()
        result.params = f"terms = {terms}   limit = {limit}"
        result.why = (
            "No title in the query matched a :Movie node, so it fell back to "
            ":Genre edges. A graph needs an entry point — it cannot start from a mood."
        )
        for row in g.genre_fallback(terms, limit=limit):
            year = f" ({row['year']})" if row["year"] else ""
            result.hits.append(
                Hit(f"{row['title']}{year}", float(row["fans"]),
                    f"{row['fans']} fans · {row['genre_hits']} genre match(es)")
            )
    except Exception as exc:  # noqa: BLE001
        result.error = f"{type(exc).__name__}: {exc}"
    return result


BACKENDS: dict[str, Callable[[str, int], BackendResult]] = {
    "postgres": postgres_backend,
    "vector": vector_backend,
    "graph": graph_backend,
}


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------


def render(result: BackendResult, explain: bool = False) -> None:
    console.print()
    console.rule(f"[bold]{result.heading}", style="dim")
    console.print(f"[dim italic]{result.why}[/dim italic]")

    if result.error:
        console.print(f"[red]unavailable — {result.error}[/red]")
    elif not result.hits:
        console.print("[yellow]— nothing —[/yellow]")
    else:
        table = Table(show_header=True, header_style="dim", box=None, pad_edge=False)
        table.add_column("#", width=3, style="dim")
        table.add_column("title", overflow="fold")
        table.add_column("score", justify="right", width=8)
        table.add_column("note", style="dim", overflow="fold")
        for i, hit in enumerate(result.hits, 1):
            score = "" if hit.score is None else f"{hit.score:.3f}"
            table.add_row(str(i), hit.title, score, hit.note)
        console.print(table)

    if explain and result.query:
        console.print(
            Panel(
                Syntax(result.query, result.language, theme="ansi_dark", word_wrap=True),
                title=f"{result.language} · {result.params}",
                title_align="left",
                border_style="dim",
            )
        )


def compare(query: str, limit: int = 10, explain: bool = False,
            only: list[str] | None = None) -> dict[str, BackendResult]:
    keys = only or list(BACKENDS)
    console.print(f"\n[bold]query:[/bold] [italic]{query}[/italic]")
    results = {}
    for key in keys:
        results[key] = BACKENDS[key](query, limit)
        render(results[key], explain=explain)
    console.print()
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cinegraph.compare",
        description="Run one query against Postgres, pgvector and Neo4j side by side.",
    )
    parser.add_argument("query", help="free text, e.g. 'lonely robot in a wasteland'")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--explain", action="store_true",
                        help="print the SQL / Cypher that actually ran")
    parser.add_argument("--only", action="append", choices=list(BACKENDS),
                        help="restrict to one backend (repeatable)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    compare(args.query, limit=args.limit, explain=args.explain, only=args.only)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
