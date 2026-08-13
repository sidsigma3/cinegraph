"""Load the MovieLens CSVs into Postgres — the source of truth.

Nothing else in this project reads the CSVs. pgvector and Neo4j are both
*projections* built by reading Postgres, which is what makes them
rebuildable. The moment a projection has a fact that Postgres doesn't,
it stops being a projection and becomes a second source of truth.
"""

from __future__ import annotations

import csv
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import psycopg

from .config import settings
from .db import SCHEMA, connect, ingest_run, init_schema, table_counts

BATCH = 5_000

# "Toy Story (1995)" -> ("Toy Story", 1995).  Titles without a trailing year
# ("Babylon 5") keep the whole string and get year = NULL.
YEAR_RE = re.compile(r"^(?P<title>.*?)\s*\((?P<year>\d{4})\)\s*$")


def split_year(raw_title: str) -> tuple[str, int | None]:
    match = YEAR_RE.match(raw_title.strip())
    if not match:
        return raw_title.strip(), None
    return match.group("title").strip(), int(match.group("year"))


def _ts(value: str) -> datetime | None:
    try:
        return datetime.fromtimestamp(int(value), tz=timezone.utc)
    except (ValueError, TypeError, OSError):
        return None


def _rows(path: Path) -> Iterator[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the dataset:\n"
            "  curl -O https://files.grouplens.org/datasets/movielens/ml-latest-small.zip\n"
            "  unzip ml-latest-small.zip"
        )
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def _batched(items: Iterable[Sequence], size: int = BATCH) -> Iterator[list[Sequence]]:
    chunk: list[Sequence] = []
    for item in items:
        chunk.append(item)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _bulk(conn: psycopg.Connection, sql: str, rows: Iterable[Sequence], label: str) -> int:
    """Batched multi-row insert.

    psycopg3's executemany() is the successor to psycopg2's execute_batch():
    it pipelines the whole batch in one round trip instead of one per row.
    """
    total = 0
    with conn.cursor() as cur:
        for chunk in _batched(rows):
            cur.executemany(sql, chunk)
            total += len(chunk)
            print(f"  {label}: {total:,}", end="\r", flush=True)
    conn.commit()
    print(f"  {label}: {total:,}   ")
    return total


# --------------------------------------------------------------------------
# per-file loaders
# --------------------------------------------------------------------------


def load_movies(conn: psycopg.Connection, data_dir: Path) -> int:
    sql = f"""
        insert into {SCHEMA}.movies (movie_id, title, year, genres)
        values (%s, %s, %s, %s)
        on conflict (movie_id) do update
            set title = excluded.title,
                year  = excluded.year,
                genres = excluded.genres
    """

    def rows() -> Iterator[tuple]:
        for row in _rows(data_dir / "movies.csv"):
            title, year = split_year(row["title"])
            genres = row["genres"]
            if genres == "(no genres listed)":
                genres = ""
            yield (int(row["movieId"]), title, year, genres)

    return _bulk(conn, sql, rows(), "movies")


def load_ratings(conn: psycopg.Connection, data_dir: Path, known: set[int]) -> int:
    sql = f"""
        insert into {SCHEMA}.ratings (user_id, movie_id, stars, rated_at)
        values (%s, %s, %s, %s)
        on conflict (user_id, movie_id) do update
            set stars = excluded.stars, rated_at = excluded.rated_at
    """

    def rows() -> Iterator[tuple]:
        for row in _rows(data_dir / "ratings.csv"):
            movie_id = int(row["movieId"])
            if movie_id not in known:
                continue  # rating for a movie missing from movies.csv
            yield (int(row["userId"]), movie_id, float(row["rating"]), _ts(row["timestamp"]))

    return _bulk(conn, sql, rows(), "ratings")


def load_tags(conn: psycopg.Connection, data_dir: Path, known: set[int]) -> int:
    sql = f"""
        insert into {SCHEMA}.tags (user_id, movie_id, tag, tagged_at)
        values (%s, %s, %s, %s)
    """

    def rows() -> Iterator[tuple]:
        for row in _rows(data_dir / "tags.csv"):
            movie_id = int(row["movieId"])
            if movie_id not in known:
                continue
            tag = row["tag"].strip()
            if not tag:
                continue
            yield (int(row["userId"]), movie_id, tag, _ts(row["timestamp"]))

    # tags has no natural primary key (a user can tag a film twice), so we
    # truncate rather than upsert to stay idempotent across reloads.
    with conn.cursor() as cur:
        cur.execute(f"truncate {SCHEMA}.tags")
    conn.commit()
    return _bulk(conn, sql, rows(), "tags")


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def run(data_dir: Path | None = None) -> dict[str, int | None]:
    data_dir = data_dir or settings.data_dir
    print(f"Loading {data_dir} into Postgres schema '{SCHEMA}'")

    init_schema()

    with connect() as conn:
        with ingest_run(conn, source=str(data_dir)) as state:
            n_movies = load_movies(conn, data_dir)

            with conn.cursor() as cur:
                cur.execute(f"select movie_id from {SCHEMA}.movies")
                known = {r["movie_id"] for r in cur.fetchall()}

            n_ratings = load_ratings(conn, data_dir, known)
            n_tags = load_tags(conn, data_dir, known)
            state["row_count"] = n_movies + n_ratings + n_tags

    counts = table_counts()
    print("\nRow counts")
    for table, n in counts.items():
        print(f"  {SCHEMA}.{table:<14} {'—' if n is None else format(n, ',')}")
    return counts


if __name__ == "__main__":  # pragma: no cover
    run()
