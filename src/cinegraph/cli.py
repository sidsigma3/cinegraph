"""One entry point for every milestone.

    cinegraph load                     M1  CSVs -> Postgres
    cinegraph status                   M1  row counts across all three stores
    cinegraph compare "..." --explain   M1/M2/M4  three stores, one query
    cinegraph embed                    M2  build the pgvector projection
    cinegraph graph build|rebuild      M3  build the Neo4j projection
    cinegraph also-liked "Toy Story"   M3  2-hop collaborative filtering
    cinegraph connection "A" "B"       M3  shortest path between two films
    cinegraph bridge-users             M3  users spanning the most genres
    cinegraph drift break|show|heal    M5  watch derived stores go stale
    cinegraph ask "..." --thread t1    M6  the three-agent LangGraph
    cinegraph tags [all|report|...]    M7  tag entity resolution
"""

from __future__ import annotations

import argparse
import sys

from rich.table import Table

from .ui import console


def cmd_status(args) -> None:
    from .db import SCHEMA, table_counts

    table = Table(title=f"CineGraph stores (schema '{SCHEMA}')", box=None,
                  header_style="dim", title_justify="left")
    table.add_column("store")
    table.add_column("object")
    table.add_column("rows", justify="right")

    try:
        for name, count in table_counts().items():
            store = "pgvector" if name == "movie_vectors" else "postgres"
            table.add_row(store, f"{SCHEMA}.{name}", "—" if count is None else f"{count:,}")
    except Exception as exc:  # noqa: BLE001
        table.add_row("postgres", "[red]unavailable[/red]", str(exc)[:60])

    try:
        from . import graph

        for label, count in graph.stats().items():
            table.add_row("neo4j", label, f"{count:,}")
    except Exception as exc:  # noqa: BLE001
        table.add_row("neo4j", "[red]unavailable[/red]", str(exc)[:60])

    console.print(table)

    from . import observability

    console.print(f"\n[dim]tracing:[/dim] {observability.status()}")


def cmd_load(args) -> None:
    from . import load

    load.run()


def cmd_embed(args) -> None:
    from . import embed

    if args.rebuild:
        embed.rebuild()
    else:
        embed.run(limit=args.limit)


def cmd_graph(args) -> None:
    from . import graph

    if args.action == "rebuild":
        console.print(graph.rebuild())
    elif args.action == "build":
        console.print(graph.build())
    else:
        console.print(graph.stats())


def cmd_compare(args) -> None:
    from . import compare

    compare.compare(args.query, limit=args.limit, explain=args.explain, only=args.only)


def cmd_also_liked(args) -> None:
    from . import graph

    rows = graph.also_liked(args.title, min_stars=args.min_stars, limit=args.limit)
    if not rows:
        console.print(f"[yellow]no film matching {args.title!r}[/yellow]")
        return
    for row in rows:
        console.print(f"  {row['title']} ({row['year']})  "
                      f"[dim]{row['shared_fans']} shared fans[/dim]")


def cmd_connection(args) -> None:
    from . import graph

    result = graph.connection(args.a, args.b)
    if not result:
        console.print("[yellow]no path found within 6 hops[/yellow]")
        return
    console.print(f"[bold]{result['hops']} hops[/bold] — a length you could not know in advance\n")
    for i, node in enumerate(result["chain"]):
        console.print(f"  {'└─ ' if i else ''}{node}")


def cmd_bridge_users(args) -> None:
    from . import graph

    for row in graph.bridge_users(limit=args.limit):
        console.print(f"  user {row['user_id']:>4}  spans {row['genres']} genres")


def cmd_drift(args) -> None:
    from . import drift

    drift.main([args.action])


def cmd_ask(args) -> None:
    from . import agents

    agents.ask(args.query, thread_id=args.thread)


def cmd_episodes(args) -> None:
    from . import episodes

    if args.action == "stats":
        console.print(episodes.stats(args.thread))
        return

    if args.action == "detail":
        if not args.id:
            console.print("[red]--id required for detail[/red]")
            return
        d = episodes.detail(args.id)
        if not d:
            console.print(f"[yellow]no episode #{args.id}[/yellow]")
            return
        e = d["episode"]
        console.print(f"[bold]episode #{e['id']}[/bold]  thread={e['thread_id']}  "
                      f"{e['created_at']:%Y-%m-%d %H:%M}")
        console.print(f"  query      {e['query']!r}")
        console.print(f"  mood       {e['mood_text']!r}")
        console.print(f"  filters    {e['hard_filters']}")
        console.print(f"  recalled   {e['recalled']}")
        console.print(f"  config     model={e['model_id']} floor={e['seed_floor']} "
                      f"min_ratings={e['min_ratings']}")
        console.print(f"\n  seeds ({len(d['seeds'])})")
        for s in d["seeds"]:
            sim = f"{s['similarity']:.3f}" if s["similarity"] is not None else "  -  "
            console.print(f"    {sim}  {s['title']}  [dim]{s['source']}[/dim]")
        shown = [c for c in d["candidates"] if c["presented"]]
        console.print(f"\n  presented ({len(shown)} of {len(d['candidates'])} candidates)")
        for c in shown:
            console.print(f"    {c['title']}  [dim]{c['avg_stars']}* from "
                          f"{c['n_ratings']} · {c['shared_fans']} shared fans[/dim]")
        dropped = [c for c in d["candidates"] if not c["survived"]]
        if dropped:
            console.print(f"\n  [dim]dropped by the floor/filters ({len(dropped)}): "
                          f"{', '.join(c['title'] for c in dropped[:8])}"
                          f"{' …' if len(dropped) > 8 else ''}[/dim]")
        if d["feedback"]:
            console.print("\n  feedback")
            for f in d["feedback"]:
                console.print(f"    {f['signal']:9} {f['title']}")
        return

    rows = episodes.recent(args.thread, limit=args.limit)
    if not rows:
        console.print("[dim]no episodes recorded yet[/dim]")
        return
    table = Table(box=None, header_style="dim")
    for col in ("id", "when", "thread", "query", "seeds", "cand", "kept", "fb"):
        table.add_column(col, overflow="fold")
    for r in rows:
        table.add_row(str(r["id"]), f"{r['created_at']:%m-%d %H:%M}", r["thread_id"],
                      (r["query"] or "")[:38], str(r["n_seeds"]), str(r["n_candidates"]),
                      str(r["n_scored"]), str(r["n_feedback"]))
    console.print(table)


def cmd_feedback(args) -> None:
    from . import episodes

    hit = episodes.add_feedback(args.thread, args.title, args.signal, args.note)
    where = f"episode #{hit['episode_id']}" if hit["episode_id"] else "no matching episode"
    console.print(f"recorded [bold]{args.signal}[/bold] for {hit['title']!r}  [dim]({where})[/dim]")


def cmd_enrich(args) -> None:
    from . import enrich
    from .config import settings

    if args.action == "discover":
        rows = enrich.discover()
        if not rows:
            console.print("[yellow]no MCP servers configured — see mcp_servers.json[/yellow]")
            return
        table = Table(box=None, header_style="dim")
        for c in ("server", "tool", "takes", "description"):
            table.add_column(c, overflow="fold")
        for r in rows:
            takes = r.get("accepts", "")
            colour = "green" if "USED" in takes else "dim"
            table.add_row(r["server"], r["name"], f"[{colour}]{takes}[/{colour}]",
                          r["description"])
        console.print(table)
        console.print(f"\n[dim]ENRICH_ENABLED={settings.enrich_enabled}[/dim]")
        if not settings.enrich_enabled:
            console.print("[yellow]enrichment is off — set ENRICH_ENABLED=true "
                          "in .env to let the pipeline call out[/yellow]")
        return

    hits = enrich.look_up(args.query or "latest movie news")
    if not hits:
        console.print("[yellow]nothing came back — check ENRICH_ENABLED and that a "
                      "server exposes a query-taking tool (`enrich discover`)[/yellow]")
    for hit in hits:
        console.print(f"[bold]{hit['server']}·{hit['tool']}[/bold]")
        console.print(hit["text"][:1500])


def cmd_mcp(args) -> None:
    from . import mcp_server

    mcp_server.main(["--http"] if args.http else [])


def cmd_memory(args) -> None:
    from . import memory
    from .config import settings

    if not settings.memory_enabled:
        console.print("[yellow]MEMORY_ENABLED is false in .env[/yellow]")
        return
    if args.action == "forget":
        memory.forget(args.thread)
        console.print(f"forgot everything for thread [bold]{args.thread}[/bold]")
        return
    rows = memory.all_for(args.thread)
    if not rows:
        console.print(f"[dim]nothing remembered for '{args.thread}' yet[/dim]")
        return
    console.print(f"[bold]{len(rows)} memory(ies) for '{args.thread}'[/bold]")
    for r in rows:
        console.print(f"  · {r.get('memory') or r.get('text')}")


def cmd_ontology(args) -> None:
    from . import ontology

    console.print(ontology.describe())


def cmd_eval(args) -> int:
    from . import evals

    if args.mode == "ledger":
        return _eval_ledger(args)

    argv = [args.mode]
    if args.kind:
        argv += ["--kind", args.kind]
    if args.json:
        argv += ["--json", args.json]
    return evals.main(argv)


def _eval_ledger(args) -> int:
    """Score real runs from the ledger — no model calls, so no quota.

    `eval local` re-runs 9 fixed cases and costs two model calls each. This
    scores what users actually asked, from what the ledger already stored, and
    writes each verdict back onto that run's Langfuse trace.
    """
    from . import evals

    verdicts = evals.score_ledger(limit=args.limit, push=not args.no_push,
                                  only_failures=args.failures)
    if not verdicts:
        where = "failing runs" if args.failures else "episodes"
        console.print(f"[green]no {where} found[/green]")
        return 0

    table = Table(box=None, header_style="dim")
    for col, justify in (("episode", "right"), ("score", "right"),
                         ("query", "left"), ("failed", "left")):
        table.add_column(col, justify=justify, overflow="fold")
    failing = 0
    for v in verdicts:
        failed = ", ".join(name for name, _, _ in v.failed)
        failing += bool(v.failed)
        colour = "red" if v.failed else "green"
        table.add_row(f"#{v.episode_id}",
                      f"[{colour}]{v.score * 100:.0f}%[/{colour}]",
                      v.query[:44], f"[red]{failed}[/red]" if failed else "")
    console.print(table)

    # the comments are the actionable part — print them for whatever failed
    for v in verdicts:
        for name, _, comment in v.failed:
            console.print(f"  [red]#{v.episode_id} {name}[/red]: {comment}")

    pushed = sum(v.pushed for v in verdicts)
    untraced = sum(1 for v in verdicts if not v.trace_id)
    console.print(f"\n{len(verdicts)} run(s), [bold]{failing} failing[/bold] · "
                  f"{pushed} score(s) written to Langfuse")
    if untraced:
        console.print(f"[dim]{untraced} run(s) predate trace_id and could not be "
                      f"scored in Langfuse[/dim]")
    return 1 if failing else 0


def cmd_tags(args) -> None:
    from . import resolve

    argv = [args.action]
    if args.title:
        argv.append(args.title)
    resolve.main(argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cinegraph", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="row counts across all three stores").set_defaults(
        func=cmd_status)
    sub.add_parser("load", help="M1 · CSVs -> Postgres").set_defaults(func=cmd_load)

    p = sub.add_parser("embed", help="M2 · build the pgvector projection")
    p.add_argument("--rebuild", action="store_true", help="re-embed everything")
    p.add_argument("--limit", type=int, help="only embed N movies (for a quick trial)")
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("graph", help="M3 · build the Neo4j projection")
    p.add_argument("action", choices=["build", "rebuild", "stats"], nargs="?", default="stats")
    p.set_defaults(func=cmd_graph)

    p = sub.add_parser("compare", help="M4 · one query, three stores")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--explain", action="store_true")
    p.add_argument("--only", action="append", choices=["postgres", "vector", "graph"])
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("also-liked", help="M3 · 2-hop collaborative filtering")
    p.add_argument("title")
    p.add_argument("--min-stars", type=float, default=4.5)
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_also_liked)

    p = sub.add_parser("connection", help="M3 · shortest path between two films")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=cmd_connection)

    p = sub.add_parser("bridge-users", help="M3 · users spanning the most genres")
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_bridge_users)

    p = sub.add_parser("drift", help="M5 · watch derived stores go stale")
    p.add_argument("action", choices=["break", "show", "heal", "revert"])
    p.set_defaults(func=cmd_drift)

    p = sub.add_parser("ask", help="M6 · the three-agent LangGraph")
    p.add_argument("query")
    p.add_argument("--thread", default="default")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("episodes", help="episodic memory — every run that happened")
    p.add_argument("action", nargs="?", default="list", choices=["list", "detail", "stats"])
    p.add_argument("--thread")
    p.add_argument("--id", type=int)
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_episodes)

    p = sub.add_parser("feedback", help="record an outcome against what was recommended")
    p.add_argument("title")
    p.add_argument("--thread", default="default")
    p.add_argument("--signal", default="liked",
                   choices=["liked", "disliked", "watched", "skipped"])
    p.add_argument("--note")
    p.set_defaults(func=cmd_feedback)

    p = sub.add_parser("enrich", help="call OUT to external MCP tools for fresh info")
    p.add_argument("action", nargs="?", default="discover", choices=["discover", "ask"])
    p.add_argument("--query")
    p.set_defaults(func=cmd_enrich)

    p = sub.add_parser("mcp", help="serve the three stores as MCP tools")
    p.add_argument("--http", action="store_true", help="streamable-http instead of stdio")
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser("memory", help="inspect or clear long-term memory (Mem0)")
    p.add_argument("action", nargs="?", default="show", choices=["show", "forget"])
    p.add_argument("--thread", default="default")
    p.set_defaults(func=cmd_memory)

    sub.add_parser("ontology", help="print the graph ontology — nodes, edges, keys").set_defaults(
        func=cmd_ontology)

    p = sub.add_parser("eval", help="evaluate the agent pipeline, locally or via LangSmith")
    p.add_argument("mode", nargs="?", default="local",
                   choices=["local", "langsmith", "sync", "ledger"])
    p.add_argument("--kind", help="only one category: semantic, named, filter, gate")
    p.add_argument("--limit", type=int, default=25,
                   help="ledger: how many recent runs to score")
    p.add_argument("--failures", action="store_true",
                   help="ledger: show only runs that failed something")
    p.add_argument("--no-push", action="store_true",
                   help="ledger: do not write scores back to Langfuse")
    p.add_argument("--json", metavar="PATH",
                   help="local: write a machine-readable report for the CI eval gate")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("tags", help="M7 · tag entity resolution")
    p.add_argument("action", nargs="?", default="all",
                   choices=["all", "embed", "cluster", "report", "push", "similar"])
    p.add_argument("title", nargs="?")
    p.set_defaults(func=cmd_tags)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        # commands that can fail (eval) return an exit code; the rest return None
        return args.func(args) or 0
    except KeyboardInterrupt:
        console.print("\n[dim]interrupted[/dim]")
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
