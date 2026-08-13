"""pgvector projection: one embedding per movie, built from Postgres.

Two decisions in here matter more than the rest of the file:

1. WHAT GOES IN THE TEXT.  Retrieval quality is decided here, not by the
   index or the distance metric. Tags are user-written impressions
   ("mindfuck", "dystopia", "time travel") — they carry the mood that title
   and genre never do. Drop them from the content string and re-embed, and
   "dreamlike film about memory" degrades noticeably. That experiment is the
   whole lesson of this milestone.

2. WHAT STAYS A COLUMN.  movie_id and year are stored as columns and
   deliberately NOT folded into the embedded text, because:
     - movie_id is an identifier, not meaning. Embedded, its digits become
       noise that pulls unrelated films together ("1995" ~ "1994").
     - year needs *exact* comparison — "after 2000" is a range predicate.
       Embeddings can only do fuzzy similarity, so a query asking for
       post-2000 films would happily return a 1999 one. Keeping year as a
       column lets a single statement do both: semantic ranking in the
       ORDER BY, hard filter in the WHERE. That combination is the reason
       pgvector-inside-Postgres beats a standalone vector service.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .config import require_google, settings
from .db import SCHEMA, connect, init_vectors

BATCH = 50
TOP_TAGS = 8


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------


def _embedder():
    """Lazy import so `compare` and `load` work without langchain installed."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=settings.embed_model,
        google_api_key=require_google(),
        # gemini-embedding-001 returns 3072 dims natively; pgvector's HNSW
        # index refuses anything over 2000. Ask for 768 up front.
        output_dimensionality=settings.embed_dims,
    )


def normalise(vec: Sequence[float]) -> list[float]:
    """Scale to unit length.

    Gemini truncates the 3072-dim vector down to 768 and does NOT re-normalise
    afterwards, so raw vectors come back with norm ≈ 0.59. Cosine ranking is
    scale-invariant so the ordering is fine either way, but normalising keeps
    `1 - (a <=> b)` an actual cosine similarity in [-1, 1] instead of a number
    that only means something relative to its neighbours.
    """
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return list(vec)
    return [x / norm for x in vec]


def to_pgvector(vec: Sequence[float]) -> str:
    """pgvector's text input format: '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


def embed_query(text: str) -> list[float]:
    return normalise(_embedder().embed_query(text))


# --------------------------------------------------------------------------
# content string
# --------------------------------------------------------------------------


def build_content(title: str, year: int | None, genres: str, tags: Iterable[str]) -> str:
    head = f"{title} ({year})" if year else title
    genre_list = ", ".join(g for g in genres.split("|") if g) or "Unclassified"
    parts = [f"{head}.", f"{genre_list}."]
    tag_list = [t for t in tags if t]
    if tag_list:
        parts.append("Tags: " + ", ".join(tag_list[:TOP_TAGS]) + ".")
    return " ".join(parts)


CONTENT_SQL = f"""
    select m.movie_id,
           m.title,
           m.year,
           m.genres,
           coalesce(t.tags, '{{}}') as tags
    from {SCHEMA}.movies m
    left join lateral (
        select array_agg(tag order by n desc, tag) as tags
        from (
            select tag, count(*) as n
            from {SCHEMA}.tags
            where movie_id = m.movie_id
            group by tag
            order by n desc, tag
            limit {TOP_TAGS}
        ) ranked
    ) t on true
"""


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------


def run(force: bool = False, limit: int | None = None) -> int:
    """Embed every movie that isn't embedded yet. Idempotent by design.

    force=True re-embeds everything — that's the rebuild path used after the
    source of truth changes (milestone 5).
    """
    init_vectors()

    sql = CONTENT_SQL
    if not force:
        sql += f"""
        where not exists (
            select 1 from {SCHEMA}.movie_vectors v where v.movie_id = m.movie_id
        )
        """
    sql += " order by m.movie_id"
    if limit:
        sql += f" limit {int(limit)}"

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            pending = cur.fetchall()

        if not pending:
            print("Nothing to embed — movie_vectors is already up to date.")
            return 0

        print(f"Embedding {len(pending):,} movies with {settings.embed_model} "
              f"@ {settings.embed_dims} dims")
        embedder = _embedder()
        done = 0

        for start in range(0, len(pending), BATCH):
            chunk = pending[start : start + BATCH]
            contents = [
                build_content(r["title"], r["year"], r["genres"], r["tags"] or [])
                for r in chunk
            ]
            vectors = embedder.embed_documents(contents)

            with conn.cursor() as cur:
                cur.executemany(
                    f"""
                    insert into {SCHEMA}.movie_vectors (movie_id, content, embedding, built_at)
                    values (%s, %s, %s::vector, now())
                    on conflict (movie_id) do update
                        set content = excluded.content,
                            embedding = excluded.embedding,
                            built_at = now()
                    """,
                    [
                        (row["movie_id"], content, to_pgvector(normalise(vec)))
                        for row, content, vec in zip(chunk, contents, vectors)
                    ],
                )
            conn.commit()
            done += len(chunk)
            print(f"  {done:,}/{len(pending):,}", end="\r", flush=True)

        print(f"  {done:,}/{len(pending):,}   ")

        with conn.cursor() as cur:
            cur.execute(f"select count(*) as n from {SCHEMA}.movie_vectors")
            total = cur.fetchone()["n"]
    print(f"movie_vectors now holds {total:,} rows")
    return done


def rebuild() -> int:
    """Drop and re-embed everything from the current state of Postgres."""
    init_vectors()
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(f"truncate {SCHEMA}.movie_vectors")
        conn.commit()
    return run(force=True)


if __name__ == "__main__":  # pragma: no cover
    run()
