"""Milestone 5 — break it on purpose.

Change the source of truth, change nothing else, and watch the two derived
stores keep confidently serving the old answer. Nothing errors. No exception
is raised. The three stores simply, quietly disagree.

That silence is the whole lesson: a derived store that cannot be regenerated
from the source of truth *is* a source of truth, and you own a consistency
problem forever.

    python -m cinegraph.drift break     # mutate Postgres only
    python -m cinegraph.drift show      # see the three stores disagree
    python -m cinegraph.drift heal      # rebuild both projections
    python -m cinegraph.drift revert    # put the title back

Note on the build plan's SQL: it uses `movie_id = 27205`, which is Inception's
id in the *full* MovieLens / TMDB. In ml-latest-small Inception is 79132, so
this module resolves the id by title instead of hard-coding either.
"""

from __future__ import annotations

import argparse
import sys

from .db import SCHEMA, connect
from .ui import console

TARGET_TITLE = "Inception"
SUFFIX = " (REMASTERED)"


def _find(cur, title: str) -> dict | None:
    cur.execute(
        f"select movie_id, title, year from {SCHEMA}.movies "
        f"where title ilike %s order by length(title) limit 1",
        (f"{title}%",),
    )
    return cur.fetchone()


def break_it() -> None:
    """Step 1 — change the source of truth, and ONLY the source of truth."""
    with connect() as conn, conn.cursor() as cur:
        movie = _find(cur, TARGET_TITLE)
        if not movie:
            console.print(f"[red]{TARGET_TITLE} not found — run the loader first.[/red]")
            return
        if movie["title"].endswith(SUFFIX):
            console.print(f"[yellow]Already broken: {movie['title']}[/yellow]")
            return
        new_title = movie["title"] + SUFFIX
        cur.execute(
            f"update {SCHEMA}.movies set title = %s where movie_id = %s",
            (new_title, movie["movie_id"]),
        )
        conn.commit()
    console.print(f"Postgres: [green]{movie['title']}[/green] -> [bold]{new_title}[/bold]")
    console.print("[dim]movie_vectors and Neo4j were not touched. Nothing errored.[/dim]")
    console.print("\nNow run: [bold]python -m cinegraph.drift show[/bold]")


def revert() -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            f"update {SCHEMA}.movies set title = replace(title, %s, '') "
            f"where title like %s returning movie_id, title",
            (SUFFIX, f"%{SUFFIX}"),
        )
        rows = cur.fetchall()
        conn.commit()
    for row in rows:
        console.print(f"reverted {row['movie_id']} -> {row['title']}")
    if not rows:
        console.print("[dim]nothing to revert[/dim]")


def show() -> None:
    """Step 2 — ask all three stores what movie 79132 is called."""
    with connect() as conn, conn.cursor() as cur:
        movie = _find(cur, TARGET_TITLE)
        if not movie:
            console.print("[red]Inception not found in Postgres.[/red]")
            return
        movie_id = movie["movie_id"]

        console.print(f"\n[bold]movie_id {movie_id}[/bold] — what does each store call it?\n")
        console.print(f"  postgres   [green]{movie['title']}[/green]   "
                      f"[dim](source of truth)[/dim]")

        cur.execute(
            f"select content from {SCHEMA}.movie_vectors where movie_id = %s", (movie_id,)
        )
        row = cur.fetchone()
        if row:
            head = row["content"].split(".")[0]
            console.print(f"  pgvector   [yellow]{head}[/yellow]   "
                          f"[dim](embedded text is stale)[/dim]")
        else:
            console.print("  pgvector   [dim]— not built —[/dim]")

    try:
        from . import graph as g

        with g.driver() as drv, g.session(drv) as sess:
            rows = g._run(
                sess, "match (m:Movie {movie_id: $id}) return m.title as title", id=movie_id
            )
        if rows:
            console.print(
                f"  neo4j      [yellow]{rows[0]['title']}[/yellow]   "
                "[dim](node property is stale)[/dim]"
            )
        else:
            console.print("  neo4j      [dim]— not built —[/dim]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"  neo4j      [red]unavailable — {exc}[/red]")

    console.print(
        "\n[dim italic]Three answers, no error, no warning. This is the same bug "
        "living in CareerPilot right now: jobs.json has 31 rows, job_chunks has 27."
        "[/dim italic]\n"
    )


def heal() -> None:
    """Step 3 — rebuild both projections from the source of truth."""
    from . import embed, graph

    console.print("[bold]rebuilding pgvector projection[/bold]")
    embed.rebuild()
    console.print("\n[bold]rebuilding neo4j projection[/bold]")
    graph.rebuild()
    console.print("\nRe-run [bold]show[/bold] — all three agree again.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cinegraph.drift")
    parser.add_argument("action", choices=["break", "show", "heal", "revert"])
    args = parser.parse_args(argv)
    {"break": break_it, "show": show, "heal": heal, "revert": revert}[args.action]()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
