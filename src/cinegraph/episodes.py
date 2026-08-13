"""Episodic memory — every run recorded as an event that happened.

Semantic memory (Mem0) holds conclusions: "Alice prefers post-2000 mind-benders."
Episodic memory holds the events those conclusions were drawn from:

    2026-08-08  thread=alice  model=gemini-2.5-flash  seed_floor=0.62
      asked      "like Inception but funnier"
      recalled   [hates horror, loves mind-benders]
      seeds      Inception (title match) · Eternal Sunshine (0.71) · ...
      candidates 40, of which 30 cleared the >= 50 ratings floor
      picked     Fight Club 4.27* / 218, Usual Suspects 4.24* / 204, ...
      feedback   liked: Fight Club

Three things become possible that were not before:

  1. "Why did it recommend that in March?" — the semantic fact that drove it
     may have been overwritten since; the episode still holds what was true then.
  2. Learning from failure — without a recorded outcome nothing can improve.
  3. Consolidation — you cannot summarise N events into a durable fact if you
     never kept the events. This table is what a consolidation job reads.

APPEND-ONLY. An episode is never updated after it is written; feedback arrives
as new rows. That is what makes it a ledger rather than a cache.

PROVENANCE. Each row stamps model_id, embed_model, seed_floor and min_ratings,
so a change in behaviour can be correlated with the change that caused it.
Without it you cannot tell a bad recommendation from a different configuration.
"""

from __future__ import annotations

import json
from typing import Any

from .config import settings
from .db import SCHEMA, connect

SCHEMA_SQL = f"""
create table if not exists {SCHEMA}.episodes (
    id            bigserial primary key,
    thread_id     text        not null,
    query         text        not null,
    mood_text     text,
    hard_filters  jsonb       not null default '{{}}'::jsonb,
    recalled      jsonb       not null default '[]'::jsonb,
    -- provenance: the configuration that produced this episode
    model_id      text,
    embed_model   text,
    seed_floor    real,
    min_ratings   integer,
    -- outcome
    gated         boolean     not null default false,
    n_seeds       integer     not null default 0,
    n_candidates  integer     not null default 0,
    n_scored      integer     not null default 0,
    final         text,
    trace         jsonb       not null default '[]'::jsonb,
    -- the Langfuse trace id for this run; an evaluator attaches its verdict here
    trace_id      text,
    created_at    timestamptz not null default now()
);

-- The ledger is append-only but its SHAPE still evolves. `create table if not
-- exists` is a no-op once the table is there, so a new column needs its own
-- statement or every existing install silently keeps the old schema.
alter table {SCHEMA}.episodes add column if not exists trace_id text;

create table if not exists {SCHEMA}.episode_seeds (
    episode_id  bigint  not null references {SCHEMA}.episodes(id) on delete cascade,
    movie_id    integer not null,
    title       text,
    source      text,
    similarity  real
);

create table if not exists {SCHEMA}.episode_candidates (
    episode_id   bigint  not null references {SCHEMA}.episodes(id) on delete cascade,
    movie_id     integer not null,
    title        text,
    shared_fans  integer,
    via          jsonb,
    survived     boolean not null default false,  -- cleared the floor + filters
    presented    boolean not null default false,  -- named in the final answer
    avg_stars    real,
    n_ratings    integer
);

create table if not exists {SCHEMA}.episode_feedback (
    id          bigserial primary key,
    episode_id  bigint      references {SCHEMA}.episodes(id) on delete set null,
    thread_id   text        not null,
    movie_id    integer,
    title       text,
    signal      text        not null check (signal in ('liked','disliked','watched','skipped')),
    note        text,
    created_at  timestamptz not null default now()
);

create index if not exists episodes_thread_idx    on {SCHEMA}.episodes (thread_id, created_at desc);
create index if not exists ep_candidates_idx      on {SCHEMA}.episode_candidates (episode_id);
create index if not exists ep_feedback_thread_idx
    on {SCHEMA}.episode_feedback (thread_id, created_at desc);
"""


def init() -> None:
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
        conn.commit()


# --------------------------------------------------------------------------
# write
# --------------------------------------------------------------------------


def _presented(title: str, final: str) -> bool:
    """Did the critic actually name this film in its answer?

    A heuristic, and deliberately a conservative one: the critic is instructed
    to write "TITLE (YEAR) — ...", so an exact title match is reliable. Films
    it was handed but did not choose stay presented=false, which is exactly the
    signal a consolidation job wants — offered but not selected.
    """
    return bool(title) and title.lower() in (final or "").lower()


def record(state: dict[str, Any], thread_id: str) -> int | None:
    """Write one episode. Returns its id, or None if recording failed.

    Called from ask() AFTER the run completes, never from inside a graph node —
    the nodes stay pure so they remain testable and so a ledger problem can
    never fail a user's query.
    """
    try:
        init()
        seeds = state.get("seeds") or []
        candidates = state.get("candidates") or []
        scored = state.get("scored") or []
        final = state.get("final") or ""
        by_id = {r["movie_id"]: r for r in scored}

        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    insert into {SCHEMA}.episodes
                        (thread_id, query, mood_text, hard_filters, recalled,
                         model_id, embed_model, seed_floor, min_ratings,
                         gated, n_seeds, n_candidates, n_scored, final, trace,
                         trace_id)
                    values (%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,
                            %s)
                    returning id
                    """,
                    (
                        thread_id,
                        state.get("query", ""),
                        state.get("mood_text"),
                        json.dumps(state.get("hard_filters") or {}),
                        json.dumps(state.get("recalled") or []),
                        settings.model,
                        settings.embed_model,
                        _seed_floor(),
                        _min_ratings(),
                        not seeds,
                        len(seeds),
                        len(candidates),
                        len(scored),
                        final,
                        json.dumps(state.get("trace") or []),
                        # the Langfuse trace this run produced, so a verdict can
                        # be attached to it later without re-running anything
                        state.get("trace_id"),
                    ),
                )
                episode_id = cur.fetchone()["id"]

                if seeds:
                    cur.executemany(
                        f"""insert into {SCHEMA}.episode_seeds
                            (episode_id, movie_id, title, source, similarity)
                            values (%s,%s,%s,%s,%s)""",
                        [
                            (episode_id, s.get("movie_id"), s.get("title"),
                             s.get("source"), s.get("similarity"))
                            for s in seeds
                        ],
                    )

                if candidates:
                    cur.executemany(
                        f"""insert into {SCHEMA}.episode_candidates
                            (episode_id, movie_id, title, shared_fans, via,
                             survived, presented, avg_stars, n_ratings)
                            values (%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s)""",
                        [
                            (
                                episode_id,
                                c["movie_id"],
                                c.get("title"),
                                c.get("shared_fans"),
                                json.dumps(c.get("via") or []),
                                c["movie_id"] in by_id,
                                _presented(c.get("title", ""), final),
                                (by_id.get(c["movie_id"]) or {}).get("avg_stars"),
                                (by_id.get(c["movie_id"]) or {}).get("n_ratings"),
                            )
                            for c in candidates
                        ],
                    )
            conn.commit()
        return episode_id
    except Exception:  # noqa: BLE001 — the ledger must never break a query
        return None


def _seed_floor() -> float | None:
    from .agents import SEED_FLOOR

    return SEED_FLOOR


def _min_ratings() -> int | None:
    from .agents import MIN_RATINGS

    return MIN_RATINGS


def add_feedback(
    thread_id: str, title: str, signal: str, note: str | None = None
) -> dict | None:
    """Attach an outcome to the most recent episode that offered this film.

    Without an outcome signal, episodes are only logs. This is what turns them
    into something a consolidation job can learn from.
    """
    init()
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                select c.episode_id, c.movie_id, c.title
                from {SCHEMA}.episode_candidates c
                join {SCHEMA}.episodes e on e.id = c.episode_id
                where e.thread_id = %s and c.title ilike %s
                order by e.created_at desc
                limit 1
                """,
                (thread_id, f"%{title}%"),
            )
            hit = cur.fetchone()

            # a film can be rated without us ever having offered it
            if not hit:
                cur.execute(
                    f"select movie_id, title from {SCHEMA}.movies where title ilike %s "
                    f"order by length(title) limit 1",
                    (f"%{title}%",),
                )
                movie = cur.fetchone()
                hit = {
                    "episode_id": None,
                    "movie_id": movie["movie_id"] if movie else None,
                    "title": movie["title"] if movie else title,
                }

            cur.execute(
                f"""insert into {SCHEMA}.episode_feedback
                    (episode_id, thread_id, movie_id, title, signal, note)
                    values (%s,%s,%s,%s,%s,%s) returning id""",
                (hit["episode_id"], thread_id, hit["movie_id"], hit["title"], signal, note),
            )
            row = cur.fetchone()
        conn.commit()
    return {**hit, "feedback_id": row["id"], "signal": signal}


# --------------------------------------------------------------------------
# read
# --------------------------------------------------------------------------


def recent(thread_id: str | None = None, limit: int = 10) -> list[dict]:
    init()
    where = "where thread_id = %s" if thread_id else ""
    params = (thread_id, limit) if thread_id else (limit,)
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            select e.*,
                   (select count(*) from {SCHEMA}.episode_feedback f
                     where f.episode_id = e.id) as n_feedback
            from {SCHEMA}.episodes e {where}
            order by created_at desc limit %s
            """,
            params,
        )
        return cur.fetchall()


def detail(episode_id: int) -> dict:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(f"select * from {SCHEMA}.episodes where id = %s", (episode_id,))
        episode = cur.fetchone()
        if not episode:
            return {}
        cur.execute(
            f"select * from {SCHEMA}.episode_seeds where episode_id = %s", (episode_id,)
        )
        seeds = cur.fetchall()
        cur.execute(
            f"""select * from {SCHEMA}.episode_candidates where episode_id = %s
                order by presented desc, survived desc, shared_fans desc""",
            (episode_id,),
        )
        candidates = cur.fetchall()
        cur.execute(
            f"select * from {SCHEMA}.episode_feedback where episode_id = %s", (episode_id,)
        )
        feedback = cur.fetchall()
    return {"episode": episode, "seeds": seeds, "candidates": candidates, "feedback": feedback}


def stats(thread_id: str | None = None) -> dict:
    """The numbers a consolidation job would act on."""
    init()
    where = "where e.thread_id = %s" if thread_id else ""
    params = (thread_id,) if thread_id else ()
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            f"""select count(*) as episodes,
                       count(*) filter (where e.gated) as gated,
                       sum(e.n_candidates) as candidates,
                       sum(e.n_scored) as scored,
                       count(distinct e.thread_id) as threads,
                       count(distinct e.model_id) as models
                from {SCHEMA}.episodes e {where}""",
            params,
        )
        out = dict(cur.fetchone())
        cur.execute(
            f"""select f.signal, count(*) as n from {SCHEMA}.episode_feedback f
                {'where f.thread_id = %s' if thread_id else ''}
                group by f.signal order by count(*) desc""",
            params,
        )
        out["feedback"] = {r["signal"]: r["n"] for r in cur.fetchall()}
    return out
