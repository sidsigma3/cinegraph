"""Neo4j projection: edges, not strings.

Genres arrive from MovieLens as "Action|Sci-Fi|Thriller" — one string. Stored
as a property, that string can only ever be *filtered*. Split into :Genre nodes
and :IN_GENRE edges, the same information can be *traversed*: films two genres
apart, users who bridge genres, the path between two films nobody linked.

Two hard rules in this module:

  * It reads from POSTGRES, never from the CSVs. Postgres is the source of
    truth; this graph is a rebuildable projection of it.
  * It only ever deletes nodes carrying a CineGraph-owned label. This Aura
    instance is shared — AuraDB Free is a single database, so labels live in
    one namespace. CareerPilot owns :Run, which is why ingest tracking here
    uses :CineRun.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from neo4j import Driver, GraphDatabase

from .config import require_neo4j, settings
from .db import SCHEMA
from .db import connect as pg_connect

# The label vocabulary, the identity rules and the relationship-type list
# all come from one declarative place. `rebuild` will not touch a node
# whose label is not in OWNED_LABELS.
from .ontology import CONSTRAINTS, OWNED_LABELS, RELATIONSHIP_TYPES

RATED_BATCH = 1_000
NODE_BATCH = 5_000


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


@contextmanager
def driver() -> Iterator[Driver]:
    uri, user, password = require_neo4j()
    try:
        # An empty graph warns UNRECOGNIZED on every label it hasn't seen yet,
        # which makes `status` unreadable before the first build. Suppress just
        # that class; real warnings still come through.
        drv = GraphDatabase.driver(
            uri,
            auth=(user, password),
            notifications_disabled_classifications=["UNRECOGNIZED"],
        )
    except (TypeError, ValueError):  # driver < 5.22 has no such config
        drv = GraphDatabase.driver(uri, auth=(user, password))
    try:
        yield drv
    finally:
        drv.close()


@contextmanager
def session(drv: Driver):
    with drv.session(database=settings.neo4j_database) as sess:
        yield sess


def _run(sess, cypher: str, **params) -> list[dict[str, Any]]:
    return [r.data() for r in sess.run(cypher, **params)]


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------


def _fetch_pg(sql: str) -> list[dict]:
    with pg_connect() as conn, conn.cursor() as cur:
        cur.execute(sql)
        return cur.fetchall()


def ensure_constraints(sess) -> None:
    for stmt in CONSTRAINTS:
        sess.run(stmt)


def build(rebuild_first: bool = False) -> dict[str, int]:
    """Project Postgres into Neo4j. Idempotent — MERGE all the way down."""
    with driver() as drv, session(drv) as sess:
        ensure_constraints(sess)

        run_id = _run(
            sess,
            "create (r:CineRun {started_at: datetime(), status: 'running'}) "
            "return elementId(r) as id",
        )[0]["id"]

        if rebuild_first:
            _delete_owned(sess)
            ensure_constraints(sess)

        counts: dict[str, int] = {}

        # --- movies + genres -------------------------------------------------
        movies = _fetch_pg(
            f"select movie_id, title, year, genres from {SCHEMA}.movies order by movie_id"
        )
        print(f"movies: {len(movies):,}")
        for start in range(0, len(movies), NODE_BATCH):
            chunk = movies[start : start + NODE_BATCH]
            sess.run(
                """
                unwind $rows as row
                merge (m:Movie {movie_id: row.movie_id})
                  set m.title = row.title, m.year = row.year
                with m, row
                unwind row.genres as genre_name
                  merge (g:Genre {name: genre_name})
                  merge (m)-[:IN_GENRE]->(g)
                """,
                rows=[
                    {
                        "movie_id": m["movie_id"],
                        "title": m["title"],
                        "year": m["year"],
                        # split the pipe string into real nodes — the whole point
                        "genres": [g for g in (m["genres"] or "").split("|") if g],
                    }
                    for m in chunk
                ],
            )
            print(f"  movies: {min(start + NODE_BATCH, len(movies)):,}", end="\r", flush=True)
        print(f"  movies: {len(movies):,}   ")
        counts["movies"] = len(movies)

        # --- users -----------------------------------------------------------
        users = _fetch_pg(f"select distinct user_id from {SCHEMA}.ratings order by user_id")
        sess.run(
            "unwind $ids as uid merge (:User {user_id: uid})",
            ids=[u["user_id"] for u in users],
        )
        counts["users"] = len(users)
        print(f"users: {len(users):,}")

        # --- ratings ---------------------------------------------------------
        # 100k edges. One statement per edge is 100k round trips to Aura;
        # UNWIND batches of ~1000 turn that into 100.
        ratings = _fetch_pg(
            f"select user_id, movie_id, stars from {SCHEMA}.ratings order by user_id, movie_id"
        )
        print(f"ratings: {len(ratings):,} edges")
        for start in range(0, len(ratings), RATED_BATCH):
            chunk = ratings[start : start + RATED_BATCH]
            sess.run(
                """
                unwind $rows as row
                match (u:User  {user_id:  row.user_id})
                match (m:Movie {movie_id: row.movie_id})
                merge (u)-[r:RATED]->(m)
                  set r.stars = row.stars
                """,
                rows=[dict(r) for r in chunk],
            )
            done = min(start + RATED_BATCH, len(ratings))
            print(f"  ratings: {done:,}/{len(ratings):,}", end="\r", flush=True)
        print(f"  ratings: {len(ratings):,}/{len(ratings):,}   ")
        counts["ratings"] = len(ratings)

        sess.run(
            "match (r:CineRun) where elementId(r) = $id "
            "set r.status='ok', r.finished_at=datetime(), r.row_count=$n",
            id=run_id,
            n=sum(counts.values()),
        )

    return counts


def _delete_owned(sess) -> None:
    """Delete only nodes carrying a CineGraph label — never a bare node.

    CALL { ... } IN TRANSACTIONS keeps the delete off the heap; without it,
    detaching 100k RATED edges in one transaction will blow Aura Free's memory.
    """
    for label in OWNED_LABELS:
        sess.run(
            f"""
            match (n:{label})
            call {{ with n detach delete n }} in transactions of 10000 rows
            """
        )
    print(f"deleted nodes labelled: {', '.join(OWNED_LABELS)}")


def rebuild() -> dict[str, int]:
    print("Rebuilding the Neo4j projection from Postgres")
    return build(rebuild_first=True)


def stats() -> dict[str, Any]:
    with driver() as drv, session(drv) as sess:
        out: dict[str, Any] = {}
        for label in OWNED_LABELS:
            out[label] = _run(sess, f"match (n:{label}) return count(n) as n")[0]["n"]
        # driven by the ontology, so a new relationship type is reported the
        # moment it is declared — previously this list was hand-maintained and
        # had already fallen behind by two types
        for rel in RELATIONSHIP_TYPES:
            out[rel] = _run(sess, f"match ()-[r:{rel}]->() return count(r) as n")[0]["n"]
    return out


# --------------------------------------------------------------------------
# queries
# --------------------------------------------------------------------------

# Ranking is done in Python rather than Cypher on purpose: `size()` applied to
# a string is deprecated across the Neo4j 5 line and `character_length()` only
# exists from 5.19, so either one would tie this project to a version range.
RESOLVE_CYPHER = """
match (m:Movie)
where toLower(m.title) = toLower($title)
   or toLower(m.title) starts with toLower($title)
   or toLower(m.title) contains toLower($title)
return m.title as title, m.movie_id as movie_id, m.year as year,
       case when toLower(m.title) = toLower($title) then 0
            when toLower(m.title) starts with toLower($title) then 1
            else 2 end as rank
limit 50
"""

ALSO_LIKED_CYPHER = """
match (seed:Movie {movie_id: $movie_id})<-[r1:RATED]-(u:User)-[r2:RATED]->(rec:Movie)
where r1.stars >= $min_stars and r2.stars >= $min_stars and rec <> seed
return rec.title       as title,
       rec.movie_id    as movie_id,
       rec.year        as year,
       count(distinct u) as shared_fans
order by shared_fans desc, title
limit $limit
"""

# Both endpoints are resolved to movie_id in Python first, so this hits the
# uniqueness index twice instead of building a 9,742 x 9,742 cartesian product.
CONNECTION_CYPHER = """
match (a:Movie {movie_id: $a_id}), (b:Movie {movie_id: $b_id})
match p = shortestPath((a)-[:RATED*..6]-(b))
return [n in nodes(p) | coalesce(n.title, 'user ' + toString(n.user_id))] as chain,
       length(p) as hops
"""

BRIDGE_USERS_CYPHER = """
match (u:User)-[:RATED]->(:Movie)-[:IN_GENRE]->(g:Genre)
with u, count(distinct g) as genres
return u.user_id as user_id, genres
order by genres desc, user_id
limit $limit
"""

GENRE_FALLBACK_CYPHER = """
match (g:Genre)
where toLower(g.name) in $terms
match (m:Movie)-[:IN_GENRE]->(g)
with m, count(distinct g) as genre_hits
match (:User)-[r:RATED]->(m)
where r.stars >= 4.0
return m.title as title, m.year as year, m.movie_id as movie_id,
       genre_hits, count(r) as fans
order by genre_hits desc, fans desc
limit $limit
"""


def _best(rows: list[dict]) -> dict | None:
    """Exact match beats prefix beats substring; shortest title breaks ties."""
    if not rows:
        return None
    return min(rows, key=lambda r: (r["rank"], len(r["title"])))


def _resolve(sess, title: str) -> dict | None:
    return _best(_run(sess, RESOLVE_CYPHER, title=title))


def resolve_title(title: str) -> dict | None:
    with driver() as drv, session(drv) as sess:
        return _resolve(sess, title)


def also_liked(title: str, min_stars: float = 4.5, limit: int = 10) -> list[dict]:
    """2-hop collaborative filtering: people who loved X also loved…

    Two hops through :User is the query SQL does badly and embeddings can't do
    at all — it's about *who rated what*, not about what the film is like.
    """
    with driver() as drv, session(drv) as sess:
        seed = _resolve(sess, title)
        if not seed:
            return []
        return _run(
            sess,
            ALSO_LIKED_CYPHER,
            movie_id=seed["movie_id"],
            min_stars=min_stars,
            limit=limit,
        )


def also_liked_ids(
    movie_ids: list[int], min_stars: float = 4.5, limit: int = 25
) -> dict[int, list[dict]]:
    """also_liked for several seeds over a single connection (used by agent 2)."""
    out: dict[int, list[dict]] = {}
    if not movie_ids:
        return out
    with driver() as drv, session(drv) as sess:
        for movie_id in movie_ids:
            out[movie_id] = _run(
                sess,
                ALSO_LIKED_CYPHER,
                movie_id=movie_id,
                min_stars=min_stars,
                limit=limit,
            )
    return out


def connection(a: str, b: str) -> dict | None:
    """Shortest path between two films through the people who rated them.

    Note you cannot know the path length in advance — that variable depth is
    exactly what neither a join nor a vector search can express.
    """
    with driver() as drv, session(drv) as sess:
        start, end = _resolve(sess, a), _resolve(sess, b)
        if not start or not end:
            return None
        rows = _run(
            sess, CONNECTION_CYPHER, a_id=start["movie_id"], b_id=end["movie_id"]
        )
    return rows[0] if rows else None


def bridge_users(limit: int = 10) -> list[dict]:
    """Users whose ratings span the most distinct genres."""
    with driver() as drv, session(drv) as sess:
        return _run(sess, BRIDGE_USERS_CYPHER, limit=limit)


def genre_fallback(terms: list[str], limit: int = 10) -> list[dict]:
    with driver() as drv, session(drv) as sess:
        return _run(sess, GENRE_FALLBACK_CYPHER, terms=terms, limit=limit)


if __name__ == "__main__":  # pragma: no cover
    print(build())
