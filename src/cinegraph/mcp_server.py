"""CineGraph as an MCP server — the three stores, exposed as tools.

WHY THIS DIRECTION, AND NOT THE OTHER
    MCP goes two ways, and only one of them belongs here.

    Consuming MCP  — letting the three agents call external MCP tools — would
    break the design. Agents here choose *stores*, they do not invent queries:
    every SQL and Cypher statement is a fixed constant with parameters filled
    in. Handing an agent a generic tool-calling surface reintroduces exactly
    the freedom this project removed on purpose.

    Serving MCP — this file — adds capability without changing anything. Any
    MCP client (Claude Desktop, Claude Code, an IDE) can now ask the three
    stores the questions only they can answer, and each tool keeps the same
    honesty contract as the pipeline: real numbers, no invention.

READ-ONLY BY CONSTRUCTION
    Every tool below reads. None writes to movies, ratings, movie_vectors or
    Neo4j, because serving has never written to them — that is the invariant
    the whole architecture rests on. An MCP client therefore cannot corrupt
    the stores no matter what it calls. The one exception is `remember_feedback`,
    which appends to the episodic ledger, and appending is all it can do.

    uv run cinegraph mcp          # stdio, for a desktop client
    uv run cinegraph mcp --http   # streamable-http, for a remote client
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from .db import SCHEMA, connect

server: Any = None


def build_server():
    from mcp.server import MCPServer

    mcp = MCPServer(
        name="cinegraph",
        title="CineGraph — three stores, three questions",
        version="0.1.0",
        instructions=(
            "CineGraph holds 9,742 films and 100,836 ratings in three stores, each "
            "answering a question the others cannot.\n\n"
            "  search_by_meaning  pgvector — 'a dreamlike film about memory'. Use when "
            "the user describes a mood or plot rather than naming a film.\n"
            "  find_by_title      Postgres — exact substring match. Use when they name a film.\n"
            "  also_liked         Neo4j — what fans of a film also loved. Two-hop "
            "collaborative filtering; ignores what the film is about.\n"
            "  connection         Neo4j — the shortest path between two films through the "
            "people who rated both. No other store can answer this.\n"
            "  top_rated          Postgres — exact filters and aggregates.\n"
            "  compare_stores     runs all three on one query, to show the difference.\n\n"
            "Every rating returned is real. Never present a figure these tools did not give you."
        ),
    )

    # ---- store 2 · pgvector ------------------------------------------------
    @mcp.tool(
        description="Find films by MEANING, not by words. Handles moods and plot "
        "descriptions — 'lonely robot in a wasteland' returns WALL-E even though "
        "the title contains none of those words. Returns cosine similarity."
    )
    def search_by_meaning(
        description: Annotated[str, Field(description="a mood, theme or plot description")],
        limit: Annotated[int, Field(description="how many films", ge=1, le=25)] = 8,
    ) -> list[dict]:
        from .embed import embed_query, to_pgvector

        vec = to_pgvector(embed_query(description))
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""select m.title, m.year, m.genres,
                           1 - (v.embedding <=> %(v)s::vector) as similarity
                    from {SCHEMA}.movie_vectors v join {SCHEMA}.movies m using (movie_id)
                    order by v.embedding <=> %(v)s::vector limit %(n)s""",
                {"v": vec, "n": limit},
            )
            return [
                {"title": r["title"], "year": r["year"], "genres": r["genres"],
                 "similarity": round(float(r["similarity"]), 3)}
                for r in cur.fetchall()
            ]

    # ---- store 1 · Postgres ------------------------------------------------
    @mcp.tool(
        description="Exact title search. Fast and literal — and blind to meaning: "
        "searching 'dreamlike' returns nothing, because no title contains that word."
    )
    def find_by_title(
        title: Annotated[str, Field(description="all or part of a film title")],
        limit: Annotated[int, Field(ge=1, le=25)] = 10,
    ) -> list[dict]:
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""select m.title, m.year, m.genres,
                           count(r.movie_id) as n_ratings,
                           round(coalesce(avg(r.stars), 0)::numeric, 2) as avg_stars
                    from {SCHEMA}.movies m
                    left join {SCHEMA}.ratings r using (movie_id)
                    where m.title ilike %(p)s
                    group by m.movie_id, m.title, m.year, m.genres
                    order by count(r.movie_id) desc limit %(n)s""",
                {"p": f"%{title}%", "n": limit},
            )
            return [dict(r) for r in cur.fetchall()]

    @mcp.tool(
        description="Top-rated films with exact filters and a minimum number of "
        "ratings. This is the shape neither the vector store nor the graph can do "
        "properly — only SQL can count."
    )
    def top_rated(
        genre: Annotated[str | None, Field(description="e.g. 'Sci-Fi', 'Comedy'")] = None,
        min_ratings: Annotated[int, Field(description="popularity floor", ge=1)] = 100,
        min_year: Annotated[int | None, Field(description="earliest release year")] = None,
        limit: Annotated[int, Field(ge=1, le=25)] = 10,
    ) -> list[dict]:
        clauses, params = [], {"min_ratings": min_ratings, "n": limit}
        if genre:
            clauses.append("m.genres ilike %(g)s")
            params["g"] = f"%{genre}%"
        if min_year:
            clauses.append("m.year >= %(y)s")
            params["y"] = min_year
        where = ("where " + " and ".join(clauses)) if clauses else ""
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""select m.title, m.year, m.genres,
                           round(avg(r.stars)::numeric, 2) as avg_stars,
                           count(*) as n_ratings
                    from {SCHEMA}.movies m join {SCHEMA}.ratings r using (movie_id)
                    {where}
                    group by m.movie_id, m.title, m.year, m.genres
                    having count(*) >= %(min_ratings)s
                    order by avg(r.stars) desc limit %(n)s""",
                params,
            )
            return [dict(r) for r in cur.fetchall()]

    # ---- store 3 · Neo4j ---------------------------------------------------
    @mcp.tool(
        description="What did fans of this film also love? Two-hop collaborative "
        "filtering through the people who rated it 4.5 stars or more. Ignores genre "
        "and plot entirely — the recommendation comes from shared taste, not similarity."
    )
    def also_liked(
        title: Annotated[str, Field(description="a film title to start from")],
        limit: Annotated[int, Field(ge=1, le=25)] = 10,
    ) -> list[dict]:
        from . import graph as g

        rows = g.also_liked(title, limit=limit)
        if not rows:
            return [{"error": f"no film matching {title!r} in the graph"}]
        return [{"title": r["title"], "year": r["year"], "shared_fans": r["shared_fans"]}
                for r in rows]

    @mcp.tool(
        description="The shortest path between two films, through the people who "
        "rated both. Variable depth up to 6 hops — you cannot know the length in "
        "advance, which is exactly why no SQL join or vector search can answer it."
    )
    def connection(
        film_a: Annotated[str, Field(description="the first film")],
        film_b: Annotated[str, Field(description="the second film")],
    ) -> dict:
        from . import graph as g

        result = g.connection(film_a, film_b)
        if not result:
            return {"connected": False, "note": "no path within 6 hops"}
        return {"connected": True, "hops": result["hops"], "path": result["chain"]}

    @mcp.tool(
        description="Users whose ratings span the most distinct genres — the people "
        "who bridge otherwise separate taste clusters."
    )
    def bridge_users(limit: Annotated[int, Field(ge=1, le=25)] = 10) -> list[dict]:
        from . import graph as g

        return g.bridge_users(limit=limit)

    # ---- all three at once --------------------------------------------------
    @mcp.tool(
        description="Run one query against all three stores and return their answers "
        "side by side. Use this to show WHY the three exist: the same English sentence "
        "produces three different answers, none of them wrong."
    )
    def compare_stores(
        query: Annotated[str, Field(description="any free-text query")],
        limit: Annotated[int, Field(ge=1, le=15)] = 5,
    ) -> dict:
        from .compare import BACKENDS

        out: dict[str, Any] = {"query": query}
        for key, backend in BACKENDS.items():
            result = backend(query, limit)
            out[key] = {
                "why": result.why,
                "error": result.error,
                "hits": [{"title": h.title, "score": h.score, "note": h.note}
                         for h in result.hits],
            }
        return out

    # ---- the episodic ledger — append only ---------------------------------
    @mcp.tool(
        description="Record that someone liked or disliked a film. Appends to the "
        "episodic ledger; it cannot modify or delete anything."
    )
    def remember_feedback(
        title: Annotated[str, Field(description="the film")],
        signal: Annotated[str, Field(description="liked, disliked, watched or skipped")],
        thread: Annotated[str, Field(description="whose opinion this is")] = "mcp",
        note: Annotated[str | None, Field(description="optional reason")] = None,
    ) -> dict:
        from . import episodes

        if signal not in {"liked", "disliked", "watched", "skipped"}:
            return {"error": "signal must be liked, disliked, watched or skipped"}
        return episodes.add_feedback(thread, title, signal, note) or {"error": "not recorded"}

    # ---- resources: browsable context, not actions -------------------------
    @mcp.resource("cinegraph://ontology", mime_type="text/plain",
                  description="The graph ontology — node types, edge types, and keys.")
    def ontology_resource() -> str:
        from . import ontology

        return ontology.describe()

    @mcp.resource("cinegraph://status", mime_type="text/plain",
                  description="Row counts across all three stores.")
    def status_resource() -> str:
        from . import graph
        from .db import table_counts

        lines = [f"{SCHEMA}.{k}: {v:,}" if v is not None else f"{SCHEMA}.{k}: —"
                 for k, v in table_counts().items()]
        try:
            lines += [f"neo4j {k}: {v:,}" for k, v in graph.stats().items()]
        except Exception as exc:  # noqa: BLE001
            lines.append(f"neo4j unavailable: {exc}")
        return "\n".join(lines)

    return mcp


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="cinegraph mcp")
    parser.add_argument("--http", action="store_true",
                        help="serve over streamable-http instead of stdio")
    args = parser.parse_args(argv)

    mcp = build_server()
    mcp.run(transport="streamable-http" if args.http else "stdio")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
