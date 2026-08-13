"""Tracing — Langfuse and/or LangSmith, chosen by what's in .env.

The two work very differently, and that difference is the whole reason this
module exists rather than nothing at all:

  LangSmith  is picked up from the ENVIRONMENT. Set LANGSMITH_TRACING=true and
             every LangChain object self-instruments. Zero code, zero control:
             you cannot scope it per call.

  Langfuse   is a CALLBACK HANDLER you pass into the invoke config. That is
             more code, but it is also why you can attach a session_id, a
             user_id and tags to one specific run — which is exactly what a
             per-thread system like this wants.

So `callbacks()` returns the handlers to hand to app.invoke(), and LangSmith
carries on doing its env-driven thing beside it if it is still switched on.
Both can run at once; neither is required.

    LANGFUSE_PUBLIC_KEY=pk-lf-...
    LANGFUSE_SECRET_KEY=sk-lf-...
    LANGFUSE_HOST=https://cloud.langfuse.com     # or your own self-hosted URL
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from .config import settings


def langfuse_configured() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def langsmith_on() -> bool:
    return (
        os.getenv("LANGSMITH_TRACING", "").lower() in {"1", "true"}
        and bool(os.getenv("LANGSMITH_API_KEY"))
    )


@lru_cache(maxsize=1)
def _client():
    """One Langfuse client per process — it owns a background flush thread."""
    from langfuse import Langfuse

    return Langfuse(
        public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
        secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
        host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
    )


@lru_cache(maxsize=1)
def _handler():
    from langfuse.langchain import CallbackHandler

    _client()  # must exist before the handler attaches to it
    return CallbackHandler()


def _quietly(call) -> None:
    """Run one tracing call, given as a zero-argument callable.

    It takes a lambda rather than (fn, *args) on purpose: the SDK's observation
    objects differ between versions, so even looking up `sp.update_trace` can
    raise AttributeError. Passing `sp.update_trace` as an argument would do that
    lookup at the call site, outside this try — which is how a missing method
    stayed invisible for so long.

    This is the ONLY place tracing exceptions get swallowed. Doing it here, on
    single calls, is what lets the context managers below keep a clean single
    `yield` — the earlier shape wrapped the yield itself in `except Exception:
    yield`, which made a failing body reach `yield` twice and turned the user's
    real error into `RuntimeError: generator didn't stop after throw()`.
    """
    try:
        call()
    except Exception:  # noqa: BLE001 — observability must never break a query
        pass


def callbacks() -> list[Any]:
    """Handlers to pass to app.invoke(config={"callbacks": ...})."""
    if not settings.tracing_enabled or not langfuse_configured():
        return []
    try:
        return [_handler()]
    except Exception:  # noqa: BLE001 — observability must never break a query
        return []


def trace_metadata(thread_id: str, query: str) -> dict:
    """Per-run attribution.

    session_id groups every turn of one conversation, so a Langfuse session
    reads as the transcript. This is the part LangSmith's env-driven tracing
    cannot express — it has no idea your threads exist.
    """
    return {
        "run_name": "cinegraph.ask",
        "metadata": {
            "langfuse_session_id": thread_id,
            "langfuse_user_id": thread_id,
            "langfuse_tags": ["cinegraph", "three-store", settings.model],
            "model": settings.model,
            "embed_model": settings.embed_model,
            "memory_enabled": settings.memory_enabled,
        },
    }


@contextmanager
def span(name: str, kind: str = "tool", **attrs):
    """Record one store call as a child span of whatever is currently running.

    Without this, Langfuse sees only LangChain objects. Everything this project
    actually does — the pgvector search, the Neo4j traversal, the Postgres
    aggregate, the Mem0 calls — happens through plain psycopg and neo4j
    drivers, so it never fires a LangChain callback and never appears.

    Measured before instrumenting: `interpreter` reported 15.9s while its only
    visible child took 2.5s. Thirteen seconds of real work, invisible.

    Langfuse v3+ is OpenTelemetry-based, so a span opened here nests correctly
    under the LangChain span the callback handler is currently inside.
    """
    if not settings.tracing_enabled or not langfuse_configured():
        yield None
        return
    # Everything that can fail without the body having started yet is handled
    # BEFORE the yield, so there is exactly one yield on every path.
    try:
        observation = _client().start_as_current_observation(name=name, as_type=kind)
        sp = observation.__enter__()
    except Exception:  # noqa: BLE001 — tracing down: run the body untraced
        yield None
        return

    result: dict[str, Any] = {}
    _quietly(lambda: sp.update(input=attrs or None))
    try:
        yield result
    except BaseException:
        # Close the span WITH the exception so Langfuse marks it failed — a
        # failed run is the one you most need to find — then re-raise the
        # original error untouched. Never swallow the caller's exception.
        _quietly(lambda: observation.__exit__(*sys.exc_info()))
        raise
    _quietly(lambda: sp.update(output=result or None))
    _quietly(lambda: observation.__exit__(None, None, None))


@contextmanager
def turn(thread_id: str, query: str):
    """One root span covering the WHOLE turn, not just the graph run.

    episodes.record() and mem0.extract() happen after app.invoke() returns, so
    without an enclosing span they open their own root context and show up in
    Langfuse as separate, session-less traces. Opening this first gives them a
    parent, and the LangChain handler nests under it too — so one turn is one
    trace, write-side included.
    """
    if not settings.tracing_enabled or not langfuse_configured():
        yield
        return
    try:
        observation = _client().start_as_current_observation(
            name="cinegraph.turn", as_type="chain")
        sp = observation.__enter__()
    except Exception:  # noqa: BLE001
        yield
        return

    # NOTE: on some Langfuse versions the chain observation has no
    # update_trace at all. Session grouping still works, because trace_metadata()
    # sends langfuse_session_id through the LangChain callback handler — this
    # call is the belt, that is the braces.
    _quietly(lambda: sp.update_trace(
        name="cinegraph.ask",
        session_id=thread_id,
        user_id=thread_id,
        input={"query": query},
        tags=["cinegraph", "three-store", settings.model],
    ))
    try:
        yield
    except BaseException:
        _quietly(lambda: observation.__exit__(*sys.exc_info()))
        raise
    _quietly(lambda: observation.__exit__(None, None, None))


def current_trace_id() -> str | None:
    """The id of the trace open right now — call this INSIDE turn().

    Without it an evaluation has nowhere to land. A score is attached to a
    trace id, so the id has to be captured while the run is happening and
    carried on the episode; there is no way to work it out afterwards.
    """
    if not settings.tracing_enabled or not langfuse_configured():
        return None
    try:
        return _client().get_current_trace_id()
    except Exception:  # noqa: BLE001
        return None


def score(trace_id: str | None, name: str, value: float | str,
          comment: str | None = None, data_type: str | None = None) -> bool:
    """Attach one evaluation result to a run that already happened.

    This is what turns Langfuse from a viewer into an eval loop: the run is
    traced live, the verdict is written back afterwards against the same trace
    id, and the UI can then filter to the runs that failed.
    """
    if not trace_id or not langfuse_configured():
        return False
    payload: dict[str, Any] = {"trace_id": trace_id, "name": name, "value": value}
    if comment:
        payload["comment"] = comment[:900]
    if data_type:
        payload["data_type"] = data_type
    try:
        _client().create_score(**payload)
        return True
    except Exception:  # noqa: BLE001
        return False


def flush() -> None:
    """Langfuse batches in the background; a short CLI can exit before it sends."""
    if not langfuse_configured():
        return
    try:
        _client().flush()
    except Exception:  # noqa: BLE001
        pass


def status() -> str:
    if not settings.tracing_enabled:
        return "off — TRACING_ENABLED=false"
    parts = []
    if langfuse_configured():
        host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
        parts.append(f"langfuse -> {host}")
    elif os.getenv("LANGFUSE_PUBLIC_KEY") or os.getenv("LANGFUSE_SECRET_KEY"):
        parts.append("langfuse: only one of PUBLIC/SECRET key is set")
    if langsmith_on():
        parts.append(f"langsmith -> project {os.getenv('LANGSMITH_PROJECT', 'default')!r}")
    return " · ".join(parts) or "no backend configured"
