"""Postgres: connections, DDL and the ingest_runs bookkeeping.

Raw SQL on purpose — no ORM. The whole point of this project is to read the
three query shapes side by side, and an ORM would hide the one that matters.

Everything lives in a dedicated schema (default ``cinegraph``) because this
Supabase database is shared with CareerPilot and table names are global
within a schema. ``movies`` is exactly the kind of name two projects collide on.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg.rows import dict_row

from .config import require_postgres, settings

SCHEMA = settings.pg_schema

if not re.fullmatch(r"[a-z_][a-z0-9_]*", SCHEMA):
    raise ValueError(f"PG_SCHEMA must be a bare lowercase identifier, got {SCHEMA!r}")


@contextmanager
def connect(autocommit: bool = False) -> Iterator[psycopg.Connection]:
    """Open a connection with dict rows and the search_path pinned to our schema."""
    with psycopg.connect(
        require_postgres(),
        row_factory=dict_row,
        autocommit=autocommit,
    ) as conn:
        yield conn


def checkpointer_conn() -> psycopg.Connection:
    """Connection tuned for LangGraph's PostgresSaver.

    The checkpointer is fussy: it needs dict rows, autocommit (it runs its own
    transactions), and prepare_threshold=0 because Supabase's poolers choke on
    server-side prepared statements. Use the SESSION pooler (5432) — the
    transaction pooler (6543) will fail here.
    """
    return psycopg.connect(
        require_postgres(),
        autocommit=True,
        row_factory=dict_row,
        prepare_threshold=0,
        # PostgresSaver issues bare CREATE TABLE, so the only way to keep its
        # checkpoint tables out of public (where careerpilot's live) is to
        # point search_path at our schema before it runs setup().
        options=f"-c search_path={SCHEMA},public",
    )


# --------------------------------------------------------------------------
# DDL
# --------------------------------------------------------------------------

SCHEMA_SQL = f"""
create schema if not exists {SCHEMA};

create table if not exists {SCHEMA}.movies (
    movie_id  integer primary key,
    title     text    not null,
    year      integer,
    genres    text    not null default ''
);

create table if not exists {SCHEMA}.ratings (
    user_id   integer not null,
    movie_id  integer not null references {SCHEMA}.movies(movie_id) on delete cascade,
    stars     real    not null,
    rated_at  timestamptz,
    primary key (user_id, movie_id)
);

create table if not exists {SCHEMA}.tags (
    user_id   integer not null,
    movie_id  integer not null references {SCHEMA}.movies(movie_id) on delete cascade,
    tag       text    not null,
    tagged_at timestamptz
);

create table if not exists {SCHEMA}.ingest_runs (
    id          bigserial primary key,
    source      text        not null,
    started_at  timestamptz not null default now(),
    finished_at timestamptz,
    row_count   integer     not null default 0,
    status      text        not null default 'running',
    note        text
);

create index if not exists movies_title_idx  on {SCHEMA}.movies (lower(title));
create index if not exists ratings_movie_idx on {SCHEMA}.ratings (movie_id);
create index if not exists tags_movie_idx    on {SCHEMA}.tags (movie_id);
create index if not exists tags_tag_idx      on {SCHEMA}.tags (lower(tag));
"""

# pgvector lives in the SAME database as the tables above. It is not a
# separate service — it is a column type. That is what makes it possible to
# write "semantically like X, made after 2000, rated by 100+ people" as one
# statement instead of two round trips plus manual reconciliation.
VECTOR_SQL = f"""
create extension if not exists vector;

create table if not exists {SCHEMA}.movie_vectors (
    movie_id  integer primary key references {SCHEMA}.movies(movie_id) on delete cascade,
    content   text    not null,
    embedding vector({settings.embed_dims}) not null,
    built_at  timestamptz not null default now()
);

create index if not exists movie_vectors_hnsw
    on {SCHEMA}.movie_vectors
    using hnsw (embedding vector_cosine_ops);
"""

TABLES = ["movies", "ratings", "tags", "movie_vectors", "ingest_runs"]


def init_schema(with_vectors: bool = False) -> None:
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
            if with_vectors:
                cur.execute(VECTOR_SQL)
        conn.commit()


def init_vectors() -> None:
    """Create the pgvector extension, table and HNSW index (milestone 2)."""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(VECTOR_SQL)
        conn.commit()


# --------------------------------------------------------------------------
# ingest_runs — every write to the source of truth gets a row
# --------------------------------------------------------------------------


@contextmanager
def ingest_run(conn: psycopg.Connection, source: str) -> Iterator[dict]:
    """Wrap a load in an ingest_runs row. Marks 'failed' and re-raises on error."""
    with conn.cursor() as cur:
        cur.execute(
            f"insert into {SCHEMA}.ingest_runs (source) values (%s) returning id",
            (source,),
        )
        run_id = cur.fetchone()["id"]
    conn.commit()

    state = {"id": run_id, "row_count": 0}
    try:
        yield state
    except Exception as exc:
        with conn.cursor() as cur:
            cur.execute(
                f"update {SCHEMA}.ingest_runs "
                f"set status='failed', finished_at=now(), note=%s where id=%s",
                (str(exc)[:500], run_id),
            )
        conn.commit()
        raise
    else:
        with conn.cursor() as cur:
            cur.execute(
                f"update {SCHEMA}.ingest_runs "
                f"set status='ok', finished_at=now(), row_count=%s where id=%s",
                (state["row_count"], run_id),
            )
        conn.commit()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def table_counts() -> dict[str, int | None]:
    """Row count per table. None means the table does not exist yet."""
    counts: dict[str, int | None] = {}
    with connect() as conn, conn.cursor() as cur:
        for table in TABLES:
            cur.execute(
                "select to_regclass(%s) as oid",
                (f"{SCHEMA}.{table}",),
            )
            if cur.fetchone()["oid"] is None:
                counts[table] = None
                continue
            cur.execute(f"select count(*) as n from {SCHEMA}.{table}")
            counts[table] = cur.fetchone()["n"]
    return counts


def drop_all(confirm: bool = False) -> None:
    """Drop the CineGraph schema. Never touches anything outside it."""
    if not confirm:
        raise RuntimeError("drop_all() requires confirm=True")
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(f"drop schema if exists {SCHEMA} cascade")
        conn.commit()
