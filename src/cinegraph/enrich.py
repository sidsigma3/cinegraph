"""Enrichment — calling OUT to external MCP tools for what MovieLens cannot know.

THE GAP THIS FILLS
    ml-latest-small stops at 2018-09-24. There is nothing in it about films
    released since, where anything streams now, how a film was received, or
    what won what. No traversal or embedding recovers information that was
    never collected.

WHERE IT IS ALLOWED TO SIT
    After the critic has chosen, never before. The picks and every number
    attached to them come from Postgres exactly as they always did; enrichment
    only adds context around an answer that is already decided.

    It deliberately does NOT let an agent query the three stores through a
    tool-calling surface. Agents here choose stores, they do not invent
    queries — every SQL and Cypher statement stays a fixed constant.

TWO RULES THAT MUST HOLD
    1. External text is never written into Postgres, pgvector or Neo4j. It is
       context for one answer, not knowledge. The stores stay rebuildable.
    2. External figures are never mixed with ours. A ★ rating in the answer
       means "MovieLens, verifiable in cinegraph.ratings". If a web result's
       IMDb score were folded in, `no_invented_numbers` would fail it — and
       would be right to. Enrichment is labelled and kept separate.

CONFIGURE
    Servers are declared in mcp_servers.json at the project root:

        {"servers": {
           "fetch":  {"command": "uvx", "args": ["mcp-server-fetch"]},
           "search": {"command": "npx", "args": ["-y", "exa-mcp-server"],
                      "env": {"EXA_API_KEY": "..."}}
        }}

    Nothing is bundled: you choose which world your agent can see.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from .config import PROJECT_ROOT, settings

CONFIG = PROJECT_ROOT / "mcp_servers.json"

# WHY NOT MATCH ON THE NAME
#     The obvious approach — keep any tool whose name contains "search" or
#     "fetch" — picks the wrong tool and then feeds it the wrong thing. Both
#     mcp-server-fetch's `fetch` and duckduckgo's `fetch_content` require a
#     `url`; handed a sentence they fail, or worse, try to resolve it. Name is a
#     hint. The schema is the contract, so classify on the schema.
QUERY_KEYS = ("query", "q", "search_query", "question", "search_term", "keywords")
URL_KEYS = ("url", "uri", "link")
LIMIT_KEYS = ("max_results", "num_results", "count", "limit", "n_results", "top_k")

# among tools that CAN take a question, prefer the one built for searching
NAME_RANK = ("search", "web_search", "web", "find", "query", "browse")

# Per-call spawn/search split, drained by look_up() into the caller's span.
# Module-level because the timing is taken deep inside an async helper that has
# no view of the span it is running under, and threading a recorder down through
# every layer would cost more clarity than it buys.
TIMINGS: list[dict] = []


def _schema(tool) -> dict:
    """MCP SDK 2.0 exposes input_schema; older clients expose inputSchema."""
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}


def query_key(tool) -> str | None:
    """The argument this tool wants a natural-language question in, if any.

    Returns None for URL-first tools. A tool that *requires* a url cannot
    answer 'what is streaming now' — it needs somebody to find the url first.
    """
    schema = _schema(tool)
    props = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    if required & set(URL_KEYS):
        return None
    return next((k for k in QUERY_KEYS if k in props), None)


def _rank(tool) -> int:
    name = tool.name.lower()
    for i, token in enumerate(NAME_RANK):
        if token in name:
            return i
    return len(NAME_RANK)


def _best_search_tool(tools: list):
    """The single tool most likely to answer a question, or None."""
    usable = [t for t in tools if query_key(t)]
    return min(usable, key=_rank) if usable else None


def load_config() -> dict[str, dict]:
    if not CONFIG.exists():
        return {}
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8")).get("servers", {}) or {}
    except Exception:  # noqa: BLE001
        return {}


def configured() -> bool:
    return settings.enrich_enabled and bool(load_config())


async def _with_server(name: str, spec: dict, fn):
    """Open one stdio MCP server, run fn(session), close it.

    The child's stderr is swallowed by default — servers print their own
    startup banners and per-request logs there, and none of it belongs in a
    user's answer. Set CINEGRAPH_MCP_DEBUG=1 to see it when a server misbehaves.
    """
    import contextlib
    import os
    import sys
    import time

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=spec["command"],
        args=spec.get("args", []),
        env=spec.get("env") or None,
    )
    debug = os.getenv("CINEGRAPH_MCP_DEBUG", "").lower() in {"1", "true", "yes"}
    with contextlib.ExitStack() as stack:
        errlog = sys.stderr if debug else stack.enter_context(
            open(os.devnull, "w", encoding="utf-8")
        )
        # Timed in two halves on purpose. In Langfuse this whole call showed as
        # one 8.19s span with no children, which cannot distinguish "the web is
        # slow" from "we pay a cold `uvx` process spawn on every single call".
        # Those have opposite fixes, so the split is the measurement.
        t0 = time.perf_counter()
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                spawned = time.perf_counter()
                out = await fn(session)
                TIMINGS.append({
                    "server": name,
                    "spawn_s": round(spawned - t0, 2),
                    "call_s": round(time.perf_counter() - spawned, 2),
                })
                return out


async def _discover(name: str, spec: dict) -> list[dict]:
    async def go(session):
        tools = (await session.list_tools()).tools
        chosen = _best_search_tool(tools)
        out = []
        for t in tools:
            key = query_key(t)
            out.append({
                "server": name,
                "name": t.name,
                # the whole point of the listing: can this answer a question?
                "accepts": (f"{key} <- USED" if chosen is not None and t is chosen
                            else key or "url only"),
                "description": (t.description or "").strip().splitlines()[0][:90],
            })
        return out

    return await _with_server(name, spec, go)


def discover() -> list[dict]:
    """What can this agent actually see? Run before trusting any of it."""
    out: list[dict] = []
    for name, spec in load_config().items():
        try:
            out += asyncio.run(_discover(name, spec))
        except Exception as exc:  # noqa: BLE001
            out.append({"server": name, "name": "(unreachable)", "accepts": "-",
                        "description": str(exc)[:90]})
    return out


async def _ask_one(name: str, spec: dict, query: str, limit: int) -> list[dict]:
    async def go(session):
        tools = (await session.list_tools()).tools
        tool = _best_search_tool(tools)
        if tool is None:
            # not a failure: a URL-only server simply has nothing to say about
            # a question. It stays configured for lookups that carry a url.
            return []
        key = query_key(tool)
        props = _schema(tool).get("properties") or {}
        args: dict[str, Any] = {key: query}
        # servers disagree on what the count argument is called; send the one
        # this server actually declares, and nothing if it declares none
        limit_key = next((k for k in LIMIT_KEYS if k in props), None)
        if limit_key:
            args[limit_key] = limit
        result = await session.call_tool(tool.name, args)
        if getattr(result, "is_error", False):
            return []
        chunks = [c.text for c in (result.content or []) if getattr(c, "text", None)]
        text = "\n".join(chunks).strip()
        if not text:
            return []
        return [{"server": name, "tool": tool.name, "text": text[:4000]}]

    return await _with_server(name, spec, go)


def look_up(query: str, limit: int = 3, stats: dict | None = None) -> list[dict]:
    """Ask every configured server one question. Failures are dropped, not raised.

    `stats`, when given, is filled with the spawn/search split — pass the dict
    yielded by observability.span() and the breakdown lands on the trace beside
    everything else, instead of only ever being visible from a local run.
    """
    if not configured():
        return []
    TIMINGS.clear()
    found: list[dict] = []
    for name, spec in load_config().items():
        try:
            found += asyncio.run(_ask_one(name, spec, query, limit))
        except Exception:  # noqa: BLE001 — enrichment is a bonus, never a dependency
            continue
    if stats is not None and TIMINGS:
        stats["servers"] = list(TIMINGS)
        stats["spawn_s"] = round(sum(t["spawn_s"] for t in TIMINGS), 2)
        stats["call_s"] = round(sum(t["call_s"] for t in TIMINGS), 2)
    return found


def for_picks(titles: list[str], limit: int = 3, stats: dict | None = None) -> str:
    """Fresh context for films the critic already chose.

    Takes the titles, not the answer text: the picks have already been decided
    from the stores, and this asks about those exact films. Returned as a
    clearly separated block so a reader can tell MovieLens from the open web.
    """
    if not configured() or not titles:
        return ""
    question = (
        f"{' '.join(titles[:3])} movie — where to stream, recent reception"
    )
    hits = look_up(question, limit, stats=stats)
    if not hits:
        return ""
    body = "\n\n".join(f"[{h['server']}·{h['tool']}]\n{h['text']}" for h in hits)
    return (
        "\n\n--- FROM THE OPEN WEB (not MovieLens; ratings above remain "
        "MovieLens-only) ---\n" + body
    )
