"""Fold MCP into the existing Harness + Ops flow — idempotently.

Not a separate diagram. MCP is two more doorways onto the SAME system:

    serving    an external client enters from the left and reads the same
               three stores the agents read — a second doorway, not a copy
    consuming  the critic's picks leave on the right, get enriched, and come
               back — after the answer is decided, never before

To make room the Harness container is widened left and extended down. Every
element already on the board keeps its position; only the container grows.

Re-runnable: it strips its own `mcp*` elements and restores the Harness to the
size it found first, so running it twice changes nothing.

    uv run python docs/add_mcp_region.py
"""

from __future__ import annotations

import json
import pathlib

BLUE = "#1971c2"
RED = "#e03131"
GREEN = "#2f9e44"
ORANGE = "#e8590c"
GREY = "#5c5f66"
TEAL = "#0c8599"
VIOLET = "#ae3ec9"   # A2A — deliberately not the Ops violet (#6741d9)

FONT = 5
PREFIX = "mcp"
_seq = [0]

# the Harness as it was before this script ever ran
BASE_HARNESS = {"x": -1320, "y": 6200, "w": 2820, "h": 1560}
# how much room the two new lanes need
LEFT_LANE = 940
# the chain itself moved up into the pipeline row, so the bottom lane only has
# to hold one row of rules
BOTTOM_LANE = 360


def _base(kind, x, y, w, h, stroke, **kw):
    _seq[0] += 1
    el = {
        "id": f"{PREFIX}{_seq[0]:05d}", "type": kind,
        "x": x, "y": y, "width": w, "height": h, "angle": 0,
        "strokeColor": stroke, "backgroundColor": kw.pop("bg", "transparent"),
        "fillStyle": "solid", "strokeWidth": kw.pop("strokeWidth", 2),
        "strokeStyle": kw.pop("strokeStyle", "solid"), "roughness": 1, "opacity": 100,
        "groupIds": [], "frameId": None,
        "roundness": {"type": 3} if kind == "rectangle" else None,
        "seed": 7000 + _seq[0] * 7, "version": 1, "versionNonce": 8000 + _seq[0] * 13,
        "isDeleted": False, "boundElements": None, "updated": 1,
        "link": None, "locked": False,
    }
    el.update(kw)
    return el


def rect(x, y, w, h, stroke=BLUE, **kw):
    return _base("rectangle", x, y, w, h, stroke, **kw)


def text(x, y, body, stroke=BLUE, size=17, align="left"):
    lines = body.split("\n")
    el = _base("text", x, y, max(len(l) for l in lines) * size * 0.52,
               len(lines) * size * 1.25, stroke)
    el.update({"text": body, "originalText": body, "fontSize": size,
               "fontFamily": FONT, "textAlign": align, "verticalAlign": "top",
               "containerId": None, "lineHeight": 1.25})
    return el


def node(cx, y, w, h, body, stroke=BLUE, size=15, **kw):
    x = cx - w / 2
    lines = body.split("\n")
    th, tw = len(lines) * size * 1.25, max(len(l) for l in lines) * size * 0.52
    return [rect(x, y, w, h, stroke, **kw),
            text(x + (w - tw) / 2, y + (h - th) / 2, body, stroke, size, "center")]


def arrow(x1, y1, x2, y2, stroke=BLUE, dashed=False, lab=None, size=14):
    el = _base("arrow", x1, y1, x2 - x1, y2 - y1, stroke,
               strokeStyle="dashed" if dashed else "solid")
    el.update({"points": [[0, 0], [x2 - x1, y2 - y1]], "lastCommittedPoint": None,
               "startBinding": None, "endBinding": None,
               "startArrowhead": None, "endArrowhead": "arrow", "elbowed": False})
    out = [el]
    if lab:
        out.append(text((x1 + x2) / 2 - len(lab) * size * 0.26,
                        (y1 + y2) / 2 - 25, lab, stroke, size))
    return out


E: list[dict] = []

HX = BASE_HARNESS["x"] - LEFT_LANE          # -2260
HB = BASE_HARNESS["y"] + BASE_HARNESS["h"]  # 7760, old bottom

# ==========================================================================
# DOORWAY 1 · SERVING — an external client reads the SAME three stores
# ==========================================================================
LANE = HX + 60                                    # left lane inside the harness

E.append(text(LANE, 6300, "DOORWAY 2 · MCP SERVING", TEAL, 22))
E.append(text(LANE, 6332, "another way in to the same stores", GREY, 15))

# the clients live OUTSIDE the harness — that is the point
E += node(HX - 480, 6420, 560, 200,
          "MCP CLIENTS   (outside)\n\nClaude Desktop · Claude Code\nIDEs · other agents\n\n"
          "no database credentials —\nonly the 8 tools below", GREY, 15)
E += arrow(HX - 200, 6520, LANE + 60, 6560, TEAL, lab="stdio / http")

E += node(LANE + 400, 6560, 800, 340,
          "mcp_server.py     MCPServer · SDK 2.0\n\n"
          "search_by_meaning    pgvector\n"
          "find_by_title        Postgres\n"
          "top_rated            Postgres\n"
          "also_liked           Neo4j\n"
          "connection           Neo4j\n"
          "bridge_users         Neo4j\n"
          "compare_stores       all three\n"
          "remember_feedback    episodes · APPEND ONLY\n\n"
          "instructions tell the client WHICH\nstore to reach for", TEAL, 15)

E += node(LANE + 400, 6950, 800, 130,
          "READ-ONLY BY CONSTRUCTION\n"
          "no insert · update · delete · merge anywhere\n"
          "an untrusted client cannot corrupt the stores", GREEN, 14)

# into the same three store drums the agents use (they sit around y 6910)
for target_x, lab in ((-246, ""), (253, ""), (764, "")):
    E += arrow(LANE + 800, 6790, target_x - 30, 6930, TEAL, dashed=True)
E.append(text(LANE + 830, 6840, "reads the SAME stores\nthe agents read —\nnot a second copy", TEAL, 15))

# ==========================================================================
# THE PIPELINE CONTINUES — drawn where the pipeline actually is
#
# This used to sit in a lane at the bottom of the board, which made it read as
# a separate system. It is not: it is what happens to a query AFTER agent 3
# has chosen, so it belongs on the same row, flowing out of the 5-picks box.
#
# The region to the right of the pipeline (x > 1450, y < 4790) is empty, so the
# chain extends into it and nothing already on the board has to move.
#
# Each hop changes protocol on purpose:
#     cinegraph --A2A--> researcher --MCP--> the open web
# A2A carries agent-to-agent intent; MCP carries agent-to-tool calls. They are
# layers of ONE request, not two competing integrations.
# ==========================================================================
PICKS_R, PICKS_MID = 685, 3885     # right edge / centre of the "5 picks" box
CH = 3770                          # the continuation row

E.append(text(1500, 3560, "THE PIPELINE CONTINUES — what happens after the picks",
              ORANGE, 24))
E.append(text(1500, 3600,
              "ml-latest-small stops at 2018-09-24, so nothing in the three stores "
              "knows what streams now.", GREY, 15))

# the connector that makes this part of the flow rather than a diagram beside it
E += arrow(PICKS_R + 10, PICKS_MID, 1550, CH + 110, ORANGE,
           lab="the answer is already decided — nothing below may change it")

E += node(1830, CH, 540, 220,
          "cinegraph\nENRICH_MODE=a2a\n\nresolves the researcher's\nAgentCard, then sends it\n"
          "ONLY the picked titles\n\nDB credentials · no web", ORANGE, 14)

E += arrow(2100, CH + 110, 2410, CH + 110, VIOLET,
           lab="A2A · message/send\nJSON-RPC over HTTP")

E += node(2760, CH, 680, 220,
          "RESEARCHER AGENT\nseparate process\n\n/.well-known/agent-card.json\n"
          "skill: film_context\n\ndecides HOW to ask, and whether one\n"
          "search was enough — that judgement is\nwhat makes it an agent, not a tool\n\n"
          "web access · NO DB credentials", VIOLET, 14)

E += arrow(2760, CH + 220, 2760, CH + 310, ORANGE,
           lab="MCP · tools/call\nJSON-RPC over stdio")

E += node(2760, CH + 310, 680, 200,
          "EXTERNAL MCP SERVERS\nmcp_servers.json\n\n"
          "duckduckgo  search(query)       no key\n"
          "duckduckgo  fetch_content(url)  for depth\n"
          "fetch       fetch(url)          url-only\n\n"
          "picked by SCHEMA, never by name", ORANGE, 14)

E += arrow(2420, CH + 410, 2190, CH + 560, GREEN, lab="one labelled block back")

E += node(1830, CH + 560, 700, 180,
          "--- FROM THE OPEN WEB ---\n(not MovieLens; ★ above stay\nMovieLens-only)\n\n"
          "lands in  state['enrichment']\nNEVER in  state['final']", GREEN, 14)

# and back to the reader — the block is printed after the picks, never inside
E += arrow(1480, CH + 650, PICKS_R + 15, 3980, GREEN,
           lab="printed after the picks")

# ==========================================================================
# the bottom lane keeps the RULES, now that the flow lives up in the pipeline
# ==========================================================================
BY = HB + 40

E.append(text(-2200, BY - 10,
              "THE RULES THAT CONSTRAIN THAT CHAIN", ORANGE, 22))

E += node(-1770, BY + 50, 860, 170,
          "WHY TWO PROTOCOLS AND NOT ONE\n\n"
          "MCP   agent -> tools   the researcher's hands\n"
          "A2A   agent -> agent   a peer with its own judgement\n\n"
          "A tool is called. An agent is asked.", VIOLET, 14)

E += node(-870, BY + 50, 860, 170,
          "LEAST PRIVILEGE BECOMES STRUCTURAL\n\n"
          "cinegraph    DB credentials, no web access\n"
          "researcher   web access, no DB credentials\n\n"
          "Neither process can do the other's job —\na boundary, not a convention.", GREEN, 14)

E += node(30, BY + 50, 860, 170,
          "ENRICH_MODE   off | direct | a2a\n\n"
          "direct   in-process, one less moving part\n"
          "a2a      separate process, real boundary\n\n"
          "Same enrichment both ways, so the cost of\nthe boundary is measured, not argued.",
          ORANGE, 14)

E += node(930, BY + 50, 860, 170,
          "GUARD — never written to a store\n\n"
          "External text is context for ONE answer,\n"
          "not knowledge. Store it and the projections\n"
          "stop being rebuildable from the source of truth.", GREEN, 14)

E += node(1950, BY + 50, 700, 170,
          "GUARD — figures never mixed\n\n"
          "Fold a web rating into the ★ and\n"
          "no_invented_numbers fails it — correctly.\n"
          "That evaluator is why the block stays separate.", GREEN, 14)

E += node(2730, BY + 50, 700, 170,
          "WHAT THIS IS NOT\n\n"
          "The agents still do not invent queries.\n"
          "Every SQL and Cypher statement remains a\n"
          "fixed constant with parameters filled in.", RED, 14, strokeStyle="dashed")

E += node(2730, BY + 250, 700, 170,
          "MCP 2.0 OUTRAN ITS ECOSYSTEM\n\n"
          "fetch and FastMCP both break on it.\n"
          "stdio gives each server its own process, so\n"
          "uvx --with 'mcp<2' pins the child, not us.", GREY, 14)

E += node(1950, BY + 250, 700, 170,
          "TRACED LIKE EVERYTHING ELSE\n\n"
          "The A2A hop and every MCP call land in\n"
          "the same Langfuse trace as the three agents,\n"
          "under one session_id per thread.", GREY, 14)

# ==========================================================================
# every doorway is traced by the SAME Ops loop
# ==========================================================================
E += arrow(LANE + 800, 6700, 1640, 6480, GREY, dashed=True)
E.append(text(1180, 6560, "MCP calls are\ntraced too", GREY, 14))


def apply(scene: dict) -> dict:
    els = [e for e in scene["elements"] if not str(e.get("id", "")).startswith(PREFIX)]

    # grow the Harness to hold the two new lanes, from its ORIGINAL size, so
    # running this twice does not keep expanding it
    for e in els:
        if (e.get("type") == "rectangle" and e.get("strokeColor") == RED
                and e.get("strokeWidth") == 3 and e.get("width", 0) > 900):
            e["x"] = HX
            e["y"] = BASE_HARNESS["y"]
            e["width"] = BASE_HARNESS["w"] + LEFT_LANE
            e["height"] = BASE_HARNESS["h"] + BOTTOM_LANE
            break

    # keep the Harness title on the new left edge
    for e in els:
        if e.get("type") == "text" and 6205 < e.get("y", 0) < 6295 \
                and -1320 <= e.get("x", 0) <= -1180:
            e["x"] = e["x"] - LEFT_LANE

    scene["elements"] = els + E
    return scene


if __name__ == "__main__":
    target = pathlib.Path(__file__).parent / "Latest-detailed.excalidraw"
    scene = json.loads(target.read_text(encoding="utf-8"))
    before = len(scene["elements"])
    kept = len([e for e in scene["elements"] if not str(e.get("id", "")).startswith(PREFIX)])
    scene = apply(scene)
    target.write_text(json.dumps(scene, indent=1), encoding="utf-8")
    print(f"kept {kept} of your elements (dropped {before - kept} from a previous run), "
          f"added {len(E)} -> {len(scene['elements'])}")
