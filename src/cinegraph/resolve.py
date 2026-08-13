"""Milestone 7 — entity resolution: "sci-fi", "scifi" and "science fiction".

MovieLens tags are free text, so those three are three separate strings today,
and every one of them is a different node if you import them naively. Graph
quality dies right here — not in schema design, which is the easy part.

This is also the only place in the project where the vector store and the graph
store actually *collaborate* rather than sitting side by side:

    pgvector decides which tags mean the same thing
    Neo4j    records that decision as (:Tag)-[:ALIAS_OF]->(:Tag) edges
    Cypher   then traverses through ALIAS_OF so variants still match

Greedy clustering, highest-frequency-first: the most used surface form wins and
becomes canonical. Deterministic, and the winner is the one users actually type.
"""

from __future__ import annotations

import argparse
import sys

from rich.table import Table

from .config import settings
from .db import SCHEMA, connect
from .ui import console

THRESHOLD = 0.92
BATCH = 50

TAG_VECTORS_SQL = f"""
create table if not exists {SCHEMA}.tag_vectors (
    tag       text primary key,
    n_uses    integer not null default 0,
    embedding vector({settings.embed_dims}) not null,
    canonical text
);
create index if not exists tag_vectors_hnsw
    on {SCHEMA}.tag_vectors using hnsw (embedding vector_cosine_ops);
"""

DISTINCT_TAGS_SQL = f"""
select lower(trim(tag)) as tag, count(*) as n_uses
from {SCHEMA}.tags
where trim(tag) <> ''
group by lower(trim(tag))
order by n_uses desc, tag
"""


# --------------------------------------------------------------------------
# step 1 — embed every distinct tag
# --------------------------------------------------------------------------


def embed_tags(force: bool = False) -> int:
    from .embed import _embedder, normalise, to_pgvector

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(TAG_VECTORS_SQL)
        conn.commit()

        with conn.cursor() as cur:
            cur.execute(DISTINCT_TAGS_SQL)
            tags = cur.fetchall()
            cur.execute(f"select tag from {SCHEMA}.tag_vectors")
            have = {r["tag"] for r in cur.fetchall()}

        pending = tags if force else [t for t in tags if t["tag"] not in have]
        console.print(f"{len(tags):,} distinct tags · {len(pending):,} to embed")
        if not pending:
            return 0

        embedder = _embedder()
        for start in range(0, len(pending), BATCH):
            chunk = pending[start : start + BATCH]
            vectors = embedder.embed_documents([c["tag"] for c in chunk])
            with conn.cursor() as cur:
                cur.executemany(
                    f"""
                    insert into {SCHEMA}.tag_vectors (tag, n_uses, embedding)
                    values (%s, %s, %s::vector)
                    on conflict (tag) do update
                        set n_uses = excluded.n_uses, embedding = excluded.embedding
                    """,
                    [
                        (c["tag"], c["n_uses"], to_pgvector(normalise(v)))
                        for c, v in zip(chunk, vectors)
                    ],
                )
            conn.commit()
            print(f"  {min(start + BATCH, len(pending)):,}/{len(pending):,}",
                  end="\r", flush=True)
        print(f"  {len(pending):,}/{len(pending):,}   ")
    return len(pending)


# --------------------------------------------------------------------------
# step 2 — cluster with pgvector
# --------------------------------------------------------------------------


def cluster(threshold: float = THRESHOLD) -> dict[str, int]:
    """Greedy, frequency-ordered clustering. All the work happens in pgvector."""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(f"update {SCHEMA}.tag_vectors set canonical = null")
        conn.commit()

        n_clusters = 0
        while True:
            with conn.cursor() as cur:
                # most-used unassigned tag becomes the next canonical form
                cur.execute(
                    f"""
                    select tag from {SCHEMA}.tag_vectors
                    where canonical is null
                    order by n_uses desc, tag
                    limit 1
                    """
                )
                seed = cur.fetchone()
                if not seed:
                    break

                # everything within `threshold` cosine of it joins the cluster.
                # The seed matches itself at similarity 1.0, so it is claimed too.
                cur.execute(
                    f"""
                    update {SCHEMA}.tag_vectors t
                    set canonical = %(seed)s
                    from (select embedding from {SCHEMA}.tag_vectors where tag = %(seed)s) s
                    where t.canonical is null
                      and 1 - (t.embedding <=> s.embedding) >= %(threshold)s
                    """,
                    {"seed": seed["tag"], "threshold": threshold},
                )
            conn.commit()
            n_clusters += 1
            if n_clusters % 100 == 0:
                print(f"  {n_clusters:,} clusters", end="\r", flush=True)

        with conn.cursor() as cur:
            cur.execute(f"select count(*) as n from {SCHEMA}.tag_vectors")
            total = cur.fetchone()["n"]
            cur.execute(
                f"select count(distinct canonical) as n from {SCHEMA}.tag_vectors"
            )
            canonical = cur.fetchone()["n"]

    print(f"  {n_clusters:,} clusters   ")
    return {"total": total, "canonical": canonical, "collapsed": total - canonical}


def report(limit: int = 15) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            select canonical,
                   count(*) as variants,
                   sum(n_uses) as uses,
                   array_agg(tag order by n_uses desc) as members
            from {SCHEMA}.tag_vectors
            where canonical is not null
            group by canonical
            having count(*) > 1
            order by count(*) desc, uses desc
            limit %s
            """,
            (limit,),
        )
        rows = cur.fetchall()
        cur.execute(f"select count(*) as n from {SCHEMA}.tag_vectors")
        total = cur.fetchone()["n"]
        cur.execute(f"select count(distinct canonical) as n from {SCHEMA}.tag_vectors")
        canonical = cur.fetchone()["n"]

    console.print(
        f"\n[bold]{total:,} distinct tags collapsed into {canonical:,} canonical ones[/bold] "
        f"[dim](-{total - canonical:,}, threshold {THRESHOLD})[/dim]\n"
    )
    table = Table(box=None, header_style="dim")
    table.add_column("canonical")
    table.add_column("n", justify="right")
    table.add_column("variants merged", overflow="fold", style="dim")
    for row in rows:
        table.add_row(
            row["canonical"],
            str(row["variants"]),
            ", ".join(m for m in row["members"] if m != row["canonical"]),
        )
    console.print(table)


# --------------------------------------------------------------------------
# step 3 — push the decision into Neo4j as ALIAS_OF edges
# --------------------------------------------------------------------------


def push_to_graph() -> dict[str, int]:
    from . import graph as g

    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            f"select tag, canonical, n_uses from {SCHEMA}.tag_vectors "
            f"where canonical is not null"
        )
        mapping = cur.fetchall()
        cur.execute(
            f"""
            select distinct m.movie_id, lower(trim(t.tag)) as tag
            from {SCHEMA}.tags t
            join {SCHEMA}.movies m using (movie_id)
            where trim(t.tag) <> ''
            """
        )
        movie_tags = cur.fetchall()

    with g.driver() as drv, g.session(drv) as sess:
        g.ensure_constraints(sess)

        sess.run(
            """
            unwind $rows as row
            merge (t:Tag {name: row.tag})
              set t.n_uses = row.n_uses, t.canonical = (row.tag = row.canonical)
            """,
            rows=[dict(r) for r in mapping],
        )
        # variants point at their canonical form; canonical tags get no self-edge
        sess.run(
            """
            unwind $rows as row
            match (v:Tag {name: row.tag}), (c:Tag {name: row.canonical})
            where v <> c
            merge (v)-[:ALIAS_OF]->(c)
            """,
            rows=[dict(r) for r in mapping],
        )
        for start in range(0, len(movie_tags), 5000):
            chunk = movie_tags[start : start + 5000]
            sess.run(
                """
                unwind $rows as row
                match (m:Movie {movie_id: row.movie_id})
                match (t:Tag {name: row.tag})
                merge (m)-[:HAS_TAG]->(t)
                """,
                rows=[dict(r) for r in chunk],
            )
            print(f"  HAS_TAG: {min(start + 5000, len(movie_tags)):,}/{len(movie_tags):,}",
                  end="\r", flush=True)
        print(f"  HAS_TAG: {len(movie_tags):,}/{len(movie_tags):,}   ")

    return {"tags": len(mapping), "has_tag": len(movie_tags)}


SHARED_TAGS_CYPHER = """
match (m:Movie)
where toLower(m.title) contains toLower($title)
with m limit 1
match (m)-[:HAS_TAG]->(:Tag)-[:ALIAS_OF*0..1]->(c:Tag)
match (other:Movie)-[:HAS_TAG]->(:Tag)-[:ALIAS_OF*0..1]->(c)
where other <> m
return other.title            as title,
       other.year             as year,
       count(distinct c)      as shared_tags,
       collect(distinct c.name)[0..6] as tags
order by shared_tags desc, title
limit $limit
"""


def shared_tags(title: str, limit: int = 10) -> list[dict]:
    """Films sharing canonical tags — variants match because we hop ALIAS_OF.

    The *0..1 is what makes this work: zero hops for a tag that is already
    canonical, one hop for a variant. Without it, a film tagged "scifi" and a
    film tagged "sci-fi" would look like they have nothing in common.
    """
    from . import graph as g

    with g.driver() as drv, g.session(drv) as sess:
        return g._run(sess, SHARED_TAGS_CYPHER, title=title, limit=limit)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def run_all(threshold: float = THRESHOLD) -> None:
    embed_tags()
    stats = cluster(threshold)
    console.print(
        f"\n{stats['total']:,} distinct tags -> {stats['canonical']:,} canonical "
        f"({stats['collapsed']:,} collapsed)"
    )
    report()
    console.print("\n[bold]pushing to Neo4j[/bold]")
    console.print(push_to_graph())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cinegraph.resolve")
    parser.add_argument(
        "action",
        choices=["all", "embed", "cluster", "report", "push", "similar"],
        nargs="?",
        default="all",
    )
    parser.add_argument("title", nargs="?", help="for `similar`")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args(argv)

    if args.action == "all":
        run_all(args.threshold)
    elif args.action == "embed":
        embed_tags()
    elif args.action == "cluster":
        console.print(cluster(args.threshold))
        report()
    elif args.action == "report":
        report()
    elif args.action == "push":
        console.print(push_to_graph())
    elif args.action == "similar":
        if not args.title:
            parser.error("similar needs a title")
        for row in shared_tags(args.title):
            console.print(
                f"  {row['title']} ({row['year']})  "
                f"[dim]{row['shared_tags']} shared: {', '.join(row['tags'])}[/dim]"
            )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
