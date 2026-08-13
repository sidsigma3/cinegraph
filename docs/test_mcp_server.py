"""Exercise the CineGraph MCP server exactly as a real client would.

This does NOT import the server and call its functions — that would prove
nothing about the protocol. It spawns `cinegraph mcp` as a child process over
stdio, does the real handshake, discovers the tools, and calls every one of
them, the same way Claude Desktop does.

    uv run python docs/test_mcp_server.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CALLS: list[tuple[str, dict]] = [
    ("find_by_title", {"title": "Blade Runner", "limit": 3}),
    ("search_by_meaning", {"description": "a lonely robot in a wasteland", "limit": 3}),
    ("top_rated", {"genre": "Sci-Fi", "min_ratings": 100, "limit": 3}),
    ("also_liked", {"title": "Memento", "limit": 3}),
    ("connection", {"film_a": "Toy Story", "film_b": "Blade Runner"}),
    ("bridge_users", {"limit": 3}),
    ("compare_stores", {"query": "dreamlike film about memory", "limit": 2}),
    ("remember_feedback", {"title": "Memento", "signal": "liked", "thread": "mcp-selftest"}),
]


def summarise(text: str, limit: int = 220) -> str:
    try:
        data = json.loads(text)
    except Exception:  # noqa: BLE001
        return " ".join(text.split())[:limit]
    if isinstance(data, list):
        head = ", ".join(
            str(d.get("title") or d.get("user_id") or d)[:34] for d in data[:3]
            if isinstance(d, (dict, str))
        )
        return f"{len(data)} rows — {head}"
    if isinstance(data, dict):
        return " ".join(json.dumps(data).split())[:limit]
    return str(data)[:limit]


async def main() -> int:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command="uv", args=["run", "cinegraph", "mcp"])

    print("spawning `uv run cinegraph mcp` over stdio …\n")
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            print(f"connected     {init.server_info.name} v{init.server_info.version}")
            print(f"protocol      {init.protocol_version}")
            print(f"instructions  {len((init.instructions or ''))} chars\n")

            tools = (await session.list_tools()).tools
            resources = (await session.list_resources()).resources
            print(f"discovered    {len(tools)} tools, {len(resources)} resources\n")

            missing = {name for name, _ in CALLS} - {t.name for t in tools}
            if missing:
                print(f"  advertised but missing: {missing}")

            ok = failed = 0
            for name, args in CALLS:
                started = time.perf_counter()
                try:
                    result = await session.call_tool(name, args)
                    took = time.perf_counter() - started
                    body = " ".join(
                        c.text for c in (result.content or []) if getattr(c, "text", None)
                    )
                    if result.is_error:
                        failed += 1
                        print(f"  FAIL  {name:20} {took:5.2f}s  {body[:150]}")
                    else:
                        ok += 1
                        print(f"  ok    {name:20} {took:5.2f}s  {summarise(body)}")
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    print(f"  FAIL  {name:20}        {type(exc).__name__}: {exc}")

            print()
            for res in resources:
                try:
                    content = await session.read_resource(res.uri)
                    body = "".join(
                        c.text for c in content.contents if getattr(c, "text", None)
                    )
                    first = next((ln for ln in body.splitlines() if ln.strip()), "")
                    print(f"  ok    {str(res.uri):26} {len(body):>5} chars  {first[:60]}")
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    print(f"  FAIL  {str(res.uri):26} {type(exc).__name__}: {exc}")

            print(f"\n{ok} tools ok, {failed} failed, {len(resources)} resources read")
            return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
