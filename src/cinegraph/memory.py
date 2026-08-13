"""Long-term memory via Mem0 — what the system learns *about you*.

The distinction that matters:

    the checkpointer  stores the TRANSCRIPT   "you said X, then Y, then Z"
    this module       stores the CONCLUSIONS  "you prefer post-2000 mind-benders"

Before this existed, `state["messages"]` was written to Postgres on every turn
and read by nobody — so a follow-up like "make them funnier" had nothing to
resolve "them" against. Mem0 closes that: it extracts durable facts from a turn
and decides, per fact, whether to ADD / UPDATE / DELETE / NOOP against what it
already knows. That routing decision is the part worth having a library for —
appending contradictions is easy, reconciling them is not.

WHAT THIS IS NOT
    It does not hold the domain. Movies, ratings and genres stay in Postgres and
    Neo4j; feeding 100k ratings in here would be a category error. Mem0 holds
    facts about a *person*, keyed by thread_id.

STORE REUSE
    No fourth database. Mem0 is pointed at the same Supabase Postgres, using
    pgvector, in the same `cinegraph` schema under its own collection so it
    cannot collide with movie_vectors. LLM and embeddings are the Gemini
    credentials already in .env.

NOTE ON GRAPH MEMORY
    mem0ai 2.0.17 ships no graph module (`mem0.graphs` does not exist and there
    is no `graph` extra), so the Mem0g relational layer described in their blog
    is not available here — this is vector + LLM extraction only. Taste modelled
    as graph structure would have to live in our own Neo4j.
"""

from __future__ import annotations

import os
from functools import lru_cache
from urllib.parse import unquote, urlparse

# Mem0 ships PostHog analytics on by default and phones home on every call.
# Off before the package is imported anywhere.
os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

# Mem0 logs a spaCy-not-installed warning on every construction. spaCy is only
# used for an optional lemmatiser we don't need; the message is pure noise.
import logging  # noqa: E402

for _name in ("mem0", "mem0.memory", "mem0.memory.utils"):
    logging.getLogger(_name).setLevel(logging.ERROR)

from .config import require_google, require_postgres, settings  # noqa: E402
from .db import SCHEMA  # noqa: E402

# Its own table in our schema — never movie_vectors.
COLLECTION = "user_memory"

TOP_K = 5
MIN_SCORE = 0.3

# Mem0's extractor is general-purpose; this keeps it on-topic and stops it
# storing one-off trivia as if it were a durable preference.
CUSTOM_INSTRUCTIONS = """You are extracting durable film-taste facts about a user.

STORE: stated preferences (genres, eras, tone, pacing), films they say they
liked or disliked, hard constraints they repeat, and who they watch with.

DO NOT STORE: the raw query text, film titles we merely recommended (they have
not seen them), or anything true only of this one turn.

Write each memory as a short third-person sentence, e.g.
"Prefers films made after 2000." / "Dislikes horror." / "Loved Memento."
"""


def _pg_parts() -> dict:
    """Split DATABASE_URL — Mem0's pgvector store wants discrete fields."""
    url = urlparse(require_postgres())
    return {
        "user": unquote(url.username or ""),
        "password": unquote(url.password or ""),
        "host": url.hostname or "",
        "port": url.port or 5432,
        "dbname": (url.path or "/postgres").lstrip("/") or "postgres",
    }


def _connection_string() -> str:
    """DATABASE_URL with search_path pinned to our schema.

    Mem0 interpolates collection_name straight into DDL, so passing
    "cinegraph.user_memory" creates a table *literally named* that, quoted,
    inside public — beside careerpilot's tables. Pinning search_path on the
    connection instead puts a plainly-named table in the right schema.
    """
    url = require_postgres()
    sep = "&" if "?" in url else "?"
    # public stays on the path so the `vector` type still resolves — the
    # extension is installed there. Same shape as db.checkpointer_conn().
    return f"{url}{sep}options=-c%20search_path%3D{SCHEMA}%2Cpublic"


def build_config() -> dict:
    return {
        "vector_store": {
            "provider": "pgvector",
            "config": {
                **_pg_parts(),
                "connection_string": _connection_string(),
                # a bare identifier — the schema comes from search_path above
                "collection_name": COLLECTION,
                "embedding_model_dims": settings.embed_dims,
                "hnsw": True,
                "diskann": False,
                # sslmode is deliberately NOT passed. Mem0's _with_sslmode()
                # re-encodes the query string with urlencode(), which turns the
                # %20 in our options value into '+'. libpq percent-decodes URI
                # queries but does not treat '+' as a space, so search_path
                # silently stops applying and the table lands in public.
                # DATABASE_URL already carries sslmode=require.
            },
        },
        "llm": {
            "provider": "gemini",
            "config": {"model": settings.model, "api_key": require_google()},
        },
        "embedder": {
            "provider": "gemini",
            "config": {
                "model": settings.embed_model,
                "api_key": require_google(),
                "embedding_dims": settings.embed_dims,
            },
        },
        "custom_instructions": CUSTOM_INSTRUCTIONS,
    }


@lru_cache(maxsize=1)
def client():
    """One Memory instance per process — it holds a connection pool."""
    from mem0 import Memory

    return Memory.from_config(build_config())


# --------------------------------------------------------------------------
# the two calls the pipeline makes
# --------------------------------------------------------------------------


def recall(query: str, thread_id: str, top_k: int = TOP_K) -> list[str]:
    """What do we already know about this user that bears on this query?

    Called by agent 1 BEFORE it interprets, so the model can resolve
    "make them funnier" and apply standing preferences the user hasn't
    repeated this turn.
    """
    try:
        result = client().search(query, filters={"user_id": thread_id}, top_k=top_k)
    except Exception:  # noqa: BLE001 — memory is an enhancement, never a dependency
        return []

    items = result.get("results", result) if isinstance(result, dict) else result
    out = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        if (item.get("score") or 1.0) < MIN_SCORE:
            continue
        text = item.get("memory") or item.get("text")
        if text:
            out.append(text)
    return out


def remember(query: str, answer: str, thread_id: str) -> int:
    """Extract durable facts from this exchange and reconcile them.

    Mem0 does the interesting part: for each candidate fact it inspects the
    most similar existing memories and chooses ADD / UPDATE / DELETE / NOOP,
    so "actually I hate Fight Club" revises rather than contradicts.
    """
    try:
        result = client().add(
            [{"role": "user", "content": query},
             {"role": "assistant", "content": answer}],
            user_id=thread_id,
            metadata={"source": "cinegraph.ask"},
        )
    except Exception:  # noqa: BLE001
        return 0
    items = result.get("results", result) if isinstance(result, dict) else result
    return len(items or [])


def all_for(thread_id: str) -> list[dict]:
    try:
        result = client().get_all(filters={"user_id": thread_id}, top_k=100)
    except Exception:  # noqa: BLE001
        return []
    return (result.get("results", result) if isinstance(result, dict) else result) or []


def forget(thread_id: str) -> None:
    client().delete_all(user_id=thread_id)


def enabled() -> bool:
    return settings.memory_enabled
