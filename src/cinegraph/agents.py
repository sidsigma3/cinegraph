"""Milestone 6 — three agents, one LangGraph, three different stores.

    START -> interpreter -> recommender -> critic -> END
                  |
                  +-- no seeds --> END

    agent 1  interpreter   pgvector   loose language -> seed movies
    agent 2  recommender   Neo4j      seeds -> candidates by traversal (NO LLM)
    agent 3  critic        Postgres   candidates -> 5 honest picks with numbers

The thing worth noticing: agent 2 never calls a model. Two-hop collaborative
filtering is deterministic — asking an LLM to do it would be slower, more
expensive and wrong. Agents choose *stores*; they don't invent queries. Most of
what gets called a "multi-agent AI system" turns out to be ordinary database
work with a model at the edges.
"""

from __future__ import annotations

import argparse
import sys
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

from .config import require_google, settings
from .db import SCHEMA, checkpointer_conn, connect
from .ui import console

MIN_RATINGS = 50
SEED_LIMIT = 4
CANDIDATE_LIMIT = 40

# Cosine search NEVER returns empty — there is always a nearest vector — so a
# nonsense query still gets neighbours and the pipeline happily recommends
# films for "asdfgh qwerty". Measured top-1 similarity on this corpus:
#
#     0.596  "asdfgh qwerty zxcvbn"        -> Cosmos
#     0.618  "xkcd ppppp vvvv"             -> Cosmos
#     0.638  "lonely robot in a wasteland" -> WALL-E
#     0.712  "dreamlike film about memory" -> Eternal Sunshine
#
# The gap is real but thin, so the threshold is only a backstop. The primary
# gate is Interpretation.is_film_request, which the model answers reliably.
SEED_FLOOR = 0.62


# --------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------


MAX_MESSAGES = 20


def _extend(left: list, right: list) -> list:
    return (left or []) + (right or [])


def _extend_capped(left: list, right: list) -> list:
    """Append, but keep only the most recent turns.

    `messages` survives in the checkpoint, so without a cap a long-lived
    thread_id grows its state forever — every checkpoint write carrying the
    entire history of that thread.
    """
    return ((left or []) + (right or []))[-MAX_MESSAGES:]


class HardFilters(BaseModel):
    min_year: int | None = Field(None, description="earliest release year, if the user asked")
    max_year: int | None = Field(None, description="latest release year, if the user asked")
    genres: list[str] = Field(default_factory=list, description="genres that MUST be present")
    exclude_genres: list[str] = Field(default_factory=list)


class Interpretation(BaseModel):
    """What agent 1 pulls out of loose language."""

    is_film_request: bool = Field(
        True,
        description="false if the input is gibberish, empty, or not a request for films at all",
    )
    mood_text: str = Field(description="a rich descriptive sentence to search semantically")
    seed_titles: list[str] = Field(
        default_factory=list, description="explicit film titles the user named, if any"
    )
    hard_filters: HardFilters = Field(default_factory=HardFilters)


class GraphState(TypedDict, total=False):
    query: str
    thread_id: str
    use_memory: bool        # evaluation turns this off for determinism
    recalled: list[str]     # long-term facts Mem0 surfaced for this turn
    mood_text: str
    seed_titles: list[str]
    hard_filters: dict
    seeds: list[dict]
    candidates: list[dict]
    # exactly the rows the critic handed to the model — kept in state so an
    # evaluator can check that every number in the answer came from here
    scored: list[dict]
    final: str
    # deliberately NOT a reducer: the trace describes a single run. With an
    # append reducer the checkpointer restores the previous run's lines and
    # every subsequent run shows them again, growing without bound.
    trace: list[str]
    messages: Annotated[list[Any], _extend_capped]


def _llm(temperature: float = 0.2):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.model,
        google_api_key=require_google(),
        temperature=temperature,
    )


def _text(message) -> str:
    """Flatten a model reply to a string.

    Older Gemini models return `.content` as a plain string; newer ones return
    a list of content blocks. Reading `.content` directly works on one and
    silently prints a list repr on the other.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ]
        return "".join(parts).strip()
    return str(content)


def _log(store: str, message: str) -> str:
    line = f"[{store}] {message}"
    console.print(f"  [dim]{line}[/dim]")
    return line


# --------------------------------------------------------------------------
# AGENT 1 — interpreter (pgvector)
# --------------------------------------------------------------------------

INTERPRETER_SYSTEM = """You turn loose movie requests into a search plan.

mood_text: rewrite the request as one vivid descriptive sentence about what the
films feel like — themes, tone, imagery. Never mention ratings, popularity or
years here; those are filters, not meaning.

seed_titles: only actual film titles the user explicitly named. Empty otherwise.

hard_filters: only constraints the user actually stated. "after 2000" ->
min_year 2000. "funnier" is a mood, not a genre filter — leave genres empty
unless a genre is named outright."""

SEED_BY_TITLE_SQL = f"""
select movie_id, title, year
from {SCHEMA}.movies
where title ilike %(pattern)s
order by length(title)
limit 1
"""

SEED_BY_VECTOR_SQL = f"""
select m.movie_id, m.title, m.year,
       1 - (v.embedding <=> %(vec)s::vector) as similarity
from {SCHEMA}.movie_vectors v
join {SCHEMA}.movies m using (movie_id)
order by v.embedding <=> %(vec)s::vector
limit %(limit)s
"""


def interpreter(state: GraphState) -> GraphState:
    """Loose language in, concrete seed movies out. Touches pgvector."""
    from . import observability
    from .embed import embed_query, to_pgvector

    query = state["query"]
    trace: list[str] = []   # a new run starts a new trace

    # --- long-term memory: what do we already know about this person? -------
    # This runs BEFORE interpretation so the model can resolve references
    # ("make them funnier") and apply standing preferences the user has not
    # repeated this turn. Distinct from the checkpointer, which stores the
    # transcript; these are the conclusions drawn from it.
    recalled: list[str] = []
    if settings.memory_enabled and state.get("use_memory", True):
        from . import memory

        with observability.span("mem0.recall", "retriever",
                                thread=state.get("thread_id")) as sp:
            recalled = memory.recall(query, state.get("thread_id") or "default")
            if sp is not None:
                sp["facts"] = recalled
        if recalled:
            trace.append(_log("mem0", f"recalled {len(recalled)} fact(s): {recalled}"))

    trace.append(_log("llm", f"interpreting {query!r}"))

    prompt: list = [("system", INTERPRETER_SYSTEM)]
    if recalled:
        prompt.append((
            "system",
            "Known preferences for this user, from previous conversations. "
            "Apply them unless this message contradicts them:\n- "
            + "\n- ".join(recalled),
        ))
    prompt.append(("human", query))

    try:
        plan: Interpretation = (
            _llm().with_structured_output(Interpretation).invoke(prompt)
        )
    except Exception as exc:  # noqa: BLE001 — degrade to using the raw query
        trace.append(_log("llm", f"structured output failed ({exc}); using raw query"))
        plan = Interpretation(mood_text=query)

    if not plan.is_film_request:
        trace.append(_log("llm", "input is not a film request — no seeding attempted"))
        return {"seeds": [], "recalled": recalled, "trace": trace,
                "hard_filters": {}, "mood_text": plan.mood_text}

    seeds: list[dict] = []

    # explicit titles first — an exact match beats a fuzzy one every time
    with connect() as conn, conn.cursor() as cur:
        for title in plan.seed_titles[:SEED_LIMIT]:
            with observability.span("postgres.title_lookup", "tool", title=title):
                cur.execute(SEED_BY_TITLE_SQL, {"pattern": f"%{title}%"})
                row = cur.fetchone()
            if row:
                seeds.append({**row, "source": f"title match {title!r}", "similarity": 1.0})
        if seeds:
            trace.append(_log("postgres", f"resolved {len(seeds)} named title(s)"))

        # then semantic seeds from the mood
        if len(seeds) < SEED_LIMIT:
            try:
                with observability.span("gemini.embed_query", "embedding",
                                        text=plan.mood_text):
                    vec = to_pgvector(embed_query(plan.mood_text))
                with observability.span("pgvector.cosine_search", "retriever",
                                        floor=SEED_FLOOR) as sp:
                    cur.execute(
                        SEED_BY_VECTOR_SQL,
                        {"vec": vec, "limit": SEED_LIMIT * 2},
                    )
                have = {s["movie_id"] for s in seeds}
                rows = cur.fetchall()
                best = max((r["similarity"] for r in rows), default=0.0)
                for row in rows:
                    if row["movie_id"] in have or len(seeds) >= SEED_LIMIT:
                        continue
                    if row["similarity"] < SEED_FLOOR:
                        continue
                    seeds.append({**row, "source": "pgvector on mood_text"})
                trace.append(
                    _log(
                        "pgvector",
                        f"mood {plan.mood_text[:48]!r} -> {len(seeds)} seed(s), "
                        f"best sim {best:.3f} (floor {SEED_FLOOR})",
                    )
                )
            except Exception as exc:  # noqa: BLE001
                trace.append(_log("pgvector", f"unavailable — {exc}"))

    for seed in seeds:
        console.print(
            f"    seed: {seed['title']} ({seed.get('year') or '?'})"
            f"  [dim]{seed.get('source', '')}[/dim]"
        )

    return {
        "mood_text": plan.mood_text,
        "seed_titles": plan.seed_titles,
        "hard_filters": plan.hard_filters.model_dump(),
        "seeds": seeds,
        "recalled": recalled,
        "trace": trace,
        "messages": [("assistant", f"Interpreted as: {plan.mood_text}")],
    }


def has_seeds(state: GraphState) -> Literal["recommender", "give_up"]:
    return "recommender" if state.get("seeds") else "give_up"


def give_up(state: GraphState) -> GraphState:
    message = (
        "I couldn't anchor that to any film in the catalogue. Try naming a film "
        "you liked, or describing the feeling more concretely — "
        "'slow, sad sci-fi about memory' works better than 'something good'."
    )
    return {
        "final": message,
        "trace": list(state.get("trace") or []) + [
            _log("none", "no seeds — conditional edge to END")],
        "messages": [("assistant", message)],
    }


# --------------------------------------------------------------------------
# AGENT 2 — recommender (Neo4j).  No LLM call. On purpose.
# --------------------------------------------------------------------------


def recommender(state: GraphState) -> GraphState:
    """Pure traversal: two hops from each seed through the people who loved it."""
    from . import graph as g
    from . import observability

    seeds = state["seeds"]
    trace = list(state.get("trace") or []) + [
        _log("neo4j", f"2-hop also_liked from {len(seeds)} seed(s), stars >= 4.5")]

    merged: dict[int, dict] = {}
    try:
        with observability.span("neo4j.also_liked", "retriever",
                                seeds=len(seeds), min_stars=4.5) as sp:
            per_seed = g.also_liked_ids([s["movie_id"] for s in seeds],
                                        limit=CANDIDATE_LIMIT)
            if sp is not None:
                sp["rows"] = sum(len(v) for v in per_seed.values())
    except Exception as exc:  # noqa: BLE001
        trace.append(_log("neo4j", f"unavailable — {exc}"))
        per_seed = {}

    seed_ids = {s["movie_id"] for s in seeds}
    seed_titles = {s["movie_id"]: s["title"] for s in seeds}

    for seed_id, rows in per_seed.items():
        for row in rows:
            if row["movie_id"] in seed_ids:
                continue  # don't recommend the seed back
            entry = merged.setdefault(
                row["movie_id"],
                {
                    "movie_id": row["movie_id"],
                    "title": row["title"],
                    "year": row["year"],
                    "shared_fans": 0,
                    "via": [],
                },
            )
            # a film reachable from two different seeds is a stronger signal
            entry["shared_fans"] += row["shared_fans"]
            entry["via"].append(seed_titles.get(seed_id, str(seed_id)))

    candidates = sorted(
        merged.values(), key=lambda c: (-len(c["via"]), -c["shared_fans"], c["title"])
    )[:CANDIDATE_LIMIT]

    trace.append(_log("neo4j", f"{len(candidates)} candidates, no LLM call made"))
    return {
        "candidates": candidates,
        "trace": trace,
        "messages": [("assistant", f"Traversal produced {len(candidates)} candidates.")],
    }


# --------------------------------------------------------------------------
# AGENT 3 — critic (Postgres)
# --------------------------------------------------------------------------

CRITIC_SQL = f"""
select m.movie_id,
       m.title,
       m.year,
       m.genres,
       count(*)     as n_ratings,
       avg(r.stars) as avg_stars
from {SCHEMA}.movies m
join {SCHEMA}.ratings r using (movie_id)
where m.movie_id = any(%(ids)s)
group by m.movie_id, m.title, m.year, m.genres
having count(*) >= %(min_ratings)s
order by avg(r.stars) desc
"""

CRITIC_SYSTEM = """You are a blunt film critic. From the candidate list, choose
up to 5 (fewer if fewer were given) and write one honest sentence each on why
it fits the request. Never remark on how many candidates you were given.

Rules:
- Cite the real numbers you were given (average stars, number of ratings, year).
  Never invent a number.
- Say something specific about the film. "You'll love it!" is not a sentence.
- If a pick is a weak fit, say so plainly.
- Format each as: `TITLE (YEAR) — avg★ from N ratings. Sentence.`
- No preamble, no closing paragraph. Five lines."""


def critic(state: GraphState) -> GraphState:
    """Facts and aggregates: the store that can actually count. Touches Postgres."""
    from . import observability

    candidates = state.get("candidates") or []
    filters = state.get("hard_filters") or {}
    trace = list(state.get("trace") or []) + [
        _log("postgres", f"aggregating ratings for {len(candidates)} candidates")]

    if not candidates:
        message = "The traversal found nothing to rank. Try a different seed film."
        return {"final": message, "trace": trace, "messages": [("assistant", message)]}

    by_id = {c["movie_id"]: c for c in candidates}
    with connect() as conn, conn.cursor() as cur:
        with observability.span("postgres.aggregate", "retriever",
                                candidates=len(by_id), min_ratings=MIN_RATINGS) as sp:
            cur.execute(
                CRITIC_SQL, {"ids": list(by_id), "min_ratings": MIN_RATINGS}
            )
            rows = cur.fetchall()
            if sp is not None:
                sp["survived"] = len(rows)

    trace.append(
        _log("postgres", f"{len(rows)} survived the >= {MIN_RATINGS} ratings floor")
    )

    kept = []
    for row in rows:
        year = row["year"]
        genres = {g.lower() for g in (row["genres"] or "").split("|") if g}
        if filters.get("min_year") and (year is None or year < filters["min_year"]):
            continue
        if filters.get("max_year") and (year is None or year > filters["max_year"]):
            continue
        want = {g.lower() for g in filters.get("genres") or []}
        if want and not (want & genres):
            continue
        block = {g.lower() for g in filters.get("exclude_genres") or []}
        if block & genres:
            continue
        kept.append({**row, "shared_fans": by_id[row["movie_id"]]["shared_fans"]})

    if filters.get("min_year") or filters.get("genres") or filters.get("exclude_genres"):
        trace.append(_log("postgres", f"{len(kept)} survived hard filters {filters}"))

    if not kept:
        message = (
            f"Everything the traversal found was either under {MIN_RATINGS} ratings "
            "or failed your filters. Loosen the constraints."
        )
        return {"final": message, "trace": trace, "messages": [("assistant", message)]}

    kept.sort(key=lambda r: (-r["shared_fans"], -float(r["avg_stars"])))
    lines = [
        f"- {r['title']} ({r['year']}) · {float(r['avg_stars']):.2f}★ from "
        f"{r['n_ratings']} ratings · {r['genres']} · {r['shared_fans']} shared fans"
        for r in kept[:20]
    ]

    known = state.get("recalled") or []
    prompt = (
        f"User asked for: {state['query']}\n"
        f"Interpreted mood: {state.get('mood_text', '')}\n"
        # standing preferences, so the rationale can reference them honestly
        + (f"Known about this user: {'; '.join(known)}\n" if known else "")
        + "\nCandidates (already filtered — these numbers are real):\n"
        + "\n".join(lines)
    )

    try:
        answer = _text(
            _llm(temperature=0.4).invoke([("system", CRITIC_SYSTEM), ("human", prompt)])
        )
        trace.append(_log("llm", "wrote 5 picks from the aggregates"))
    except Exception as exc:  # noqa: BLE001
        trace.append(_log("llm", f"unavailable — {exc}; returning raw ranking"))
        answer = "\n".join(lines[:5])

    return {
        "final": answer,
        "scored": [
            {
                "movie_id": r["movie_id"],
                "title": r["title"],
                "year": r["year"],
                "genres": r["genres"],
                "n_ratings": int(r["n_ratings"]),
                "avg_stars": round(float(r["avg_stars"]), 2),
                "shared_fans": r["shared_fans"],
            }
            for r in kept[:20]
        ],
        "trace": trace,
        "messages": [("assistant", answer)],
    }


# --------------------------------------------------------------------------
# graph
# --------------------------------------------------------------------------


def build_app(checkpointer=None):
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(GraphState)
    builder.add_node("interpreter", interpreter)
    builder.add_node("recommender", recommender)
    builder.add_node("critic", critic)
    builder.add_node("give_up", give_up)

    builder.add_edge(START, "interpreter")
    builder.add_conditional_edges(
        "interpreter", has_seeds, {"recommender": "recommender", "give_up": "give_up"}
    )
    builder.add_edge("recommender", "critic")
    builder.add_edge("critic", END)
    builder.add_edge("give_up", END)

    return builder.compile(checkpointer=checkpointer)


def run_once(query: str) -> dict:
    """Run the pipeline with no checkpointer and no console noise.

    Evaluation wants a pure function: same query in, same work done, nothing
    written to the checkpoint tables and no thread state leaking between cases.
    """
    app = build_app(checkpointer=None)
    with console.capture():
        # use_memory=False: an eval case must depend only on its own input, not
        # on whatever a previous session happened to teach the system.
        return app.invoke(
            {"query": query, "use_memory": False, "messages": [("human", query)]}
        )


def ask(query: str, thread_id: str = "default") -> dict:
    """Run the pipeline with a Postgres-backed checkpointer keyed by thread_id.

    The `with` here is load-bearing. This used to call turn.__enter__() and then
    turn.__exit__() at the bottom of the function, which meant any exception on
    the way skipped the exit entirely: the root span stayed open, the OTel
    context stayed attached, and the failed run — the single run most worth
    looking at — never arrived in Langfuse at all.
    """
    from . import observability

    with observability.turn(thread_id, query):
        return _run_turn(query, thread_id)


def _run_turn(query: str, thread_id: str) -> dict:
    """One turn, inside an already-open root span."""
    from langgraph.checkpoint.postgres import PostgresSaver

    from . import observability

    conn = checkpointer_conn()
    # Captured here, inside the open root span. It goes onto the episode so an
    # evaluator can attach a verdict to THIS run later, long after it finished.
    trace_id = observability.current_trace_id()
    try:
        saver = PostgresSaver(conn)
        saver.setup()  # creates checkpoint tables in the cinegraph schema
        app = build_app(checkpointer=saver)

        console.print(f"\n[bold]query:[/bold] [italic]{query}[/italic]  "
                      f"[dim](thread {thread_id})[/dim]\n")
        # Langfuse is a callback handler, so tracing is attached per call —
        # which is what lets one run carry a session_id and tags.
        config = {"configurable": {"thread_id": thread_id},
                  "callbacks": observability.callbacks(),
                  **observability.trace_metadata(thread_id, query)}
        state = app.invoke(
            {"query": query, "thread_id": thread_id, "messages": [("human", query)]},
            config=config,
        )
    finally:
        conn.close()
        # a short-lived CLI can exit before the background batch is sent
        observability.flush()

    # --- episodic memory: record what happened ----------------------------
    # Written here rather than inside a node, so the nodes stay pure and a
    # ledger failure can never break a user's query. Append-only.
    from . import episodes

    state["trace_id"] = trace_id
    with observability.span("episodes.record", "tool", thread=thread_id) as sp:
        episode_id = episodes.record(state, thread_id)
        if sp is not None:
            sp["episode_id"] = episode_id
    if episode_id:
        console.print(f"  [dim][episode] recorded #{episode_id}[/dim]")
    state["episode_id"] = episode_id

    # --- write side of memory --------------------------------------------
    # After answering, hand the exchange to Mem0. It extracts durable facts and
    # decides ADD / UPDATE / DELETE / NOOP against what it already holds, so a
    # later "actually I hate Fight Club" revises rather than contradicts.
    if settings.memory_enabled and state.get("final"):
        from . import memory

        with observability.span("mem0.extract", "tool", thread=thread_id) as sp:
            stored = memory.remember(query, state["final"], thread_id)
            if sp is not None:
                sp["facts_written"] = stored
        if stored:
            console.print(f"  [dim][mem0] stored {stored} fact(s) for '{thread_id}'[/dim]")

    # --- enrichment: the one thing no store here can know -----------------
    # LAST, and deliberately so. Everything above has already been written:
    # the answer is decided, the episode recorded, the facts remembered. What
    # comes back from the open web lands in its OWN key and is never merged
    # into state["final"], because episodes.record() persists final — merging
    # would write external text into a store and break rule 1.
    from . import enrich

    if enrich.configured() and state.get("final"):
        # exactly the films the critic named — the same test the ledger used
        # to set `presented`, so the two can never disagree about the picks
        titles = [r["title"] for r in state.get("scored") or []
                  if episodes._presented(r.get("title", ""), state["final"])]
        with observability.span("enrich.for_picks", "tool", thread=thread_id) as sp:
            # sp is the span's own output dict, so the spawn/search split lands
            # on the trace rather than only in a local print
            extra = enrich.for_picks(titles, stats=sp)
            if sp is not None:
                sp["titles"] = titles
                sp["chars"] = len(extra)
        state["enrichment"] = extra
        if extra:
            console.print(f"  [dim][enrich] {len(extra)} chars about "
                          f"{len(titles[:3])} film(s) from the open web[/dim]")

    observability.flush()

    console.print("\n[bold]trace[/bold] — which store each agent touched")
    for line in state.get("trace", []):
        console.print(f"  [dim]{line}[/dim]")

    console.print("\n[bold]picks[/bold]")
    console.print(state.get("final", "(nothing)"))
    # printed after the picks, never spliced into them: every ★ above is
    # MovieLens and stays checkable against cinegraph.ratings
    if state.get("enrichment"):
        console.print(f"[dim]{state['enrichment']}[/dim]")
    console.print()
    return state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cinegraph.agents")
    parser.add_argument("query")
    parser.add_argument("--thread", default="default", help="checkpoint thread_id")
    args = parser.parse_args(argv)
    ask(args.query, thread_id=args.thread)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
