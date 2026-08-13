"""Append detail to the hand-arranged board without disturbing it.

Reads docs/Latest.excalidraw, keeps every element exactly where it was placed
by hand, and adds four regions in the empty space around it:

    right, upper   OBSERVE & EVALUATE   LangSmith spans + the 7 evaluators
    right, lower   THE ONTOLOGY         the node and edge types, as declared
    below          CONTEXT PER AGENT    what each one actually receives
    below, right   WHAT A QUERY NEVER   the read-only guarantee, spelled out

    uv run python docs/augment_excalidraw.py
    -> docs/Latest-detailed.excalidraw
"""

from __future__ import annotations

import json
import pathlib

BLUE = "#1971c2"
RED = "#e03131"
GREEN = "#2f9e44"
ORANGE = "#e8590c"
GREY = "#5c5f66"
VIOLET = "#6741d9"

FONT = 5
_seq = [9000]


def _base(kind, x, y, w, h, stroke, **kw):
    _seq[0] += 1
    el = {
        "id": f"aug{_seq[0]:05d}", "type": kind,
        "x": x, "y": y, "width": w, "height": h, "angle": 0,
        "strokeColor": stroke, "backgroundColor": kw.pop("bg", "transparent"),
        "fillStyle": "solid", "strokeWidth": kw.pop("strokeWidth", 2),
        "strokeStyle": kw.pop("strokeStyle", "solid"), "roughness": 1, "opacity": 100,
        "groupIds": [], "frameId": None,
        "roundness": {"type": 3} if kind == "rectangle" else None,
        "seed": 5000 + _seq[0] * 7, "version": 1, "versionNonce": 6000 + _seq[0] * 13,
        "isDeleted": False, "boundElements": None, "updated": 1,
        "link": None, "locked": False,
    }
    el.update(kw)
    return el


def rect(x, y, w, h, stroke=BLUE, **kw):
    return _base("rectangle", x, y, w, h, stroke, **kw)


def text(x, y, body, stroke=BLUE, size=20, align="left"):
    lines = body.split("\n")
    w = max(len(ln) for ln in lines) * size * 0.52
    h = len(lines) * size * 1.25
    el = _base("text", x, y, w, h, stroke)
    el.update({"text": body, "originalText": body, "fontSize": size,
               "fontFamily": FONT, "textAlign": align, "verticalAlign": "top",
               "containerId": None, "lineHeight": 1.25})
    return el


def panel(x, y, w, h, title, body, stroke=BLUE, tsize=22, bsize=17):
    return [rect(x, y, w, h, stroke),
            text(x + 20, y + 16, title, stroke, tsize),
            text(x + 20, y + 16 + tsize * 1.6, body, stroke, bsize)]


def arrow(x1, y1, x2, y2, stroke=BLUE, dashed=False, lab=None, size=15):
    el = _base("arrow", x1, y1, x2 - x1, y2 - y1, stroke,
               strokeStyle="dashed" if dashed else "solid")
    el.update({"points": [[0, 0], [x2 - x1, y2 - y1]], "lastCommittedPoint": None,
               "startBinding": None, "endBinding": None,
               "startArrowhead": None, "endArrowhead": "arrow", "elbowed": False})
    out = [el]
    if lab:
        out.append(text((x1 + x2) / 2 - len(lab) * size * 0.26, (y1 + y2) / 2 - 24,
                        lab, stroke, size))
    return out


NEW: list[dict] = []

def node(cx, y, w, h, body, stroke=BLUE, size=16, **kw):
    """A box centred on cx, with its text centred inside."""
    x = cx - w / 2
    lines = body.split("\n")
    th = len(lines) * size * 1.25
    tw = max(len(ln) for ln in lines) * size * 0.52
    return [rect(x, y, w, h, stroke, **kw),
            text(x + (w - tw) / 2, y + (h - th) / 2, body, stroke, size, "center")]


def down(cx, y1, y2, stroke=BLUE, lab=None, dashed=False, size=14):
    """A vertical arrow with the label sitting to its right."""
    out = arrow(cx, y1, cx, y2, stroke, dashed)
    if lab:
        out.append(text(cx + 14, (y1 + y2) / 2 - size * 0.8, lab, stroke, size))
    return out


# ==========================================================================
# 1 · THE ARCHITECTURE DIAGRAM
#
# Shape carries meaning, so the picture argues on its own:
#   ellipse   = a node that calls a model
#   rectangle = deterministic — no model involved
#   cylinder  = a store
#   diamond   = a decision
# Agent 2 is drawn as a RECTANGLE on purpose: it is the only agent that makes
# no model call, and that should be visible before you read a word.
# ==========================================================================


def ellipse(cx, cy, w, h, body, stroke=RED, size=15, **kw):
    lines = body.split("\n")
    th, tw = len(lines) * size * 1.25, max(len(l) for l in lines) * size * 0.52
    return [_base("ellipse", cx - w / 2, cy - h / 2, w, h, stroke, **kw),
            text(cx - tw / 2, cy - th / 2, body, stroke, size, "center")]


def diamond(cx, cy, w, h, body, stroke=GREY, size=13, **kw):
    lines = body.split("\n")
    th, tw = len(lines) * size * 1.25, max(len(l) for l in lines) * size * 0.52
    return [_base("diamond", cx - w / 2, cy - h / 2, w, h, stroke, **kw),
            text(cx - tw / 2, cy - th / 2, body, stroke, size, "center")]


def drum(cx, y, w, h, body, stroke=BLUE, size=14):
    lid = 16
    x = cx - w / 2
    els = [_base("ellipse", x, y, w, lid, stroke, bg="#ffffff")]
    for side in (x, x + w):
        els.append(_base("line", side, y + lid / 2, 0, h - lid, stroke) | {
            "points": [[0, 0], [0, h - lid]], "lastCommittedPoint": None,
            "startBinding": None, "endBinding": None,
            "startArrowhead": None, "endArrowhead": None, "elbowed": False})
    els.append(_base("ellipse", x, y + h - lid, w, lid, stroke, bg="#ffffff"))
    lines = body.split("\n")
    tw = max(len(l) for l in lines) * size * 0.52
    els.append(text(cx - tw / 2, y + h + 8, body, stroke, size, "center"))
    return els


def container(x, y, w, h, title, subtitle="", stroke=RED, tsize=24):
    out = [rect(x, y, w, h, stroke, strokeWidth=3),
           text(x + 22, y + 16, title, stroke, tsize)]
    if subtitle:
        out.append(text(x + 22, y + 16 + tsize * 1.3, subtitle, stroke, 15))
    return out


# ---- HARNESS -------------------------------------------------------------
HX, HY, HW, HH = -1320, 6200, 2820, 1560
NEW += container(HX, HY, HW, HH, "CineGraph Harness",
                 "LangGraph · LangChain · Pydantic · psycopg · neo4j", RED)
NEW.append(text(HX + 22, HY + 76,
                "One turn: everything inside is ephemeral — except what reaches memory.", GREY, 15))

# inputs
IX = HX + 40
for i, (lbl, col) in enumerate([("User Query", GREEN), ("System Prompt", GREY),
                                ("Recalled Facts (Mem0)", GREEN)]):
    NEW += node(IX + 150, HY + 300 + i * 62, 300, 50, lbl, col, 15)
    NEW += arrow(IX + 300, HY + 325 + i * 62, IX + 400, HY + 390, GREY)

NEW += node(IX + 560, HY + 355, 300, 76,
            "Working Memory\nassembled per node, then discarded", GREY, 14)
NEW += arrow(IX + 710, HY + 393, IX + 810, HY + 393, GREY)

# ---- LOOP ----------------------------------------------------------------
LX, LY, LW, LH = HX + 850, HY + 200, 1880, 420
NEW += container(LX, LY, LW, LH, "The Pipeline",
                 "fixed order — no router. Each agent owns one store.", ORANGE, 22)

A1 = LX + 250
A2 = LX + 760
A3 = LX + 1270
AY = LY + 250

NEW += ellipse(A1, AY, 300, 120, "AGENT 1 · Interpreter\n(Gemini)\nwords → seed films", RED)
NEW += diamond(A1 + 250, AY, 190, 120, "seeds\nfound?", GREY)
# node() centres on cx and takes y as the TOP edge — the arrows either side
# already assume this box spans A2-150 .. A2+150
NEW += node(A2, AY - 55, 300, 110,
            "AGENT 2 · Recommender\n\nNO MODEL CALL\n2-hop traversal", BLUE, 15)
NEW += ellipse(A3, AY, 300, 120, "AGENT 3 · Critic\n(Gemini)\nfilter, then write", RED)
NEW += node(LX + 1600, AY - 40, 220, 80, "Reply\n5 picks", GREEN, 16)

NEW += arrow(A1 + 150, AY, A1 + 155, AY, RED)
NEW += arrow(A1 + 345, AY, A2 - 150, AY, ORANGE, lab="4 seeds")
NEW += arrow(A2 + 150, AY, A3 - 150, AY, ORANGE, lab="40 candidates")
NEW += arrow(A3 + 150, AY, LX + 1600, AY, ORANGE)
NEW += arrow(A1 + 250, AY + 60, A1 + 250, AY + 130, GREY, dashed=True, lab="no → give up")

# ---- STORES --------------------------------------------------------------
SY = HY + 700
NEW.append(text(HX + 40, SY - 34, "THE THREE STORES — read-only during a turn", BLUE, 18))
NEW += drum(A1, SY, 230, 110, "pgvector\nMEANING · cosine", BLUE)
NEW += drum(A2, SY, 230, 110, "Neo4j\nCONNECTIONS · 2-hop", BLUE)
NEW += drum(A3, SY, 230, 110, "Postgres\nFACTS · aggregates", BLUE)

NEW += arrow(A1, SY, A1, AY + 62, BLUE, lab="top-k cosine")
NEW += arrow(A2, SY, A2, AY + 57, BLUE, lab="Cypher traversal")
NEW += arrow(A3, SY, A3, AY + 62, BLUE, lab="avg ★ + counts")

# ---- MEMORY --------------------------------------------------------------
MY = HY + 1020
NEW.append(text(HX + 40, MY - 34,
                "MEMORY — the only thing a turn writes", GREEN, 18))

NEW += node(HX + 260, MY + 20, 380, 110,
            "PROCEDURAL\nprompts · SEED_FLOOR 0.62\nMIN_RATINGS 50\n(frozen in source)", GREY, 14)
NEW += drum(A1, MY, 260, 110, "SEMANTIC · user_memory\nMem0 · durable facts", GREEN)
NEW += drum(A2, MY, 260, 110, "EPISODIC · episodes\nSQL · dated events", GREEN)

NEW += arrow(A1 - 40, MY, A1 - 60, AY + 62, GREEN, dashed=True, lab="recall")
NEW += arrow(A3 - 40, AY + 62, A2 + 60, MY, GREEN, lab="record the run")
NEW += arrow(LX + 1600, AY + 40, A1 + 60, MY, GREEN, dashed=True, lab="extract facts")

NEW += diamond(A3, MY + 55, 260, 130, "consolidate\nafter N\nepisodes?", GREY, 13,
               strokeStyle="dashed")
NEW += arrow(A2 + 130, MY + 55, A3 - 130, MY + 55, GREY, dashed=True)
NEW += ellipse(A3 + 340, MY + 55, 280, 110,
               "Summariser\n(cheaper model)\nNOT BUILT YET", GREY, 14, strokeStyle="dashed")
NEW += arrow(A3 + 130, MY + 55, A3 + 200, MY + 55, GREY, dashed=True)
NEW += arrow(A3 + 340, MY - 5, A1 + 130, MY + 20, GREY, dashed=True, lab="distil into facts")

# ---- OPS -----------------------------------------------------------------
OX, OY, OW, OH = HX + 2960, HY, 1180, 1400
NEW += container(OX, OY, OW, OH, "CineGraph Ops",
                 "Langfuse · evals.py — the loop around the loop", VIOLET)

OC = OX + OW / 2
NEW += node(OC, OY + 110, 900, 100,
            "TRACE — 1 per turn\nLangfuse · 17 spans · session = thread_id", VIOLET, 15)
NEW += arrow(OC, OY + 210, OC, OY + 270, VIOLET)

NEW += node(OC - 240, OY + 270, 420, 110,
            "EVAL — was it right?\n7 evaluators\n6 need no judge", VIOLET, 14)
NEW += node(OC + 240, OY + 270, 420, 110,
            "OBSERVE — was it healthy?\ntokens · latency · cost\nmem0.recall = 8.2s", VIOLET, 14)
NEW += arrow(OC - 240, OY + 380, OC, OY + 440, VIOLET)
NEW += arrow(OC + 240, OY + 380, OC, OY + 440, VIOLET)

NEW += node(OC, OY + 440, 900, 110,
            "DIAGNOSE — where and why did it break?\n"
            'the COMMENT says what it saw:\n"none of [WALL] in seeds [Moon, Blade Runner…]"',
            VIOLET, 14)
NEW += arrow(OC, OY + 550, OC, OY + 620, VIOLET)

NEW += diamond(OC, OY + 690, 340, 150, "GATE\nis the CODE wrong\nor the TEST?", GREY, 14)
NEW += arrow(OC - 170, OY + 690, OC - 380, OY + 690, RED, lab="code")
NEW += arrow(OC + 170, OY + 690, OC + 380, OY + 690, GREEN, lab="test")
NEW += node(OC - 520, OY + 690, 280, 90, "fix the\nPIPELINE", RED, 15)
NEW += node(OC + 520, OY + 690, 280, 90, "fix the\nFIXTURE", GREEN, 15)

NEW += arrow(OC, OY + 765, OC, OY + 860, VIOLET, lab="eval passed")
NEW += node(OC, OY + 860, 900, 130,
            "RELEASE — ship the fix safely\nnew prompt version · model config\nSEED_FLOOR · MIN_RATINGS\n"
            "every episode stamps which config produced it", VIOLET, 14)

# the feedback loop back into the harness
NEW += arrow(OX, OY + 925, HX + HW - 40, HY + 500, VIOLET, dashed=True)
NEW.append(text(OX - 640, OY + 690, "improved prompt + config", VIOLET, 16))
NEW += arrow(HX + HW - 30, HY + 300, OX + 20, OY + 160, VIOLET, dashed=True, lab="spans")

# ==========================================================================

# ==========================================================================
# 2 · THE ONTOLOGY — right column, lower
# ==========================================================================
X, W = 780, 300
Y2 = 5900
NEW.append(text(-1240, Y2 - 40, "THE ONTOLOGY — one declaration, everything derived", ORANGE, 24))

NEW += panel(
    -1240, Y2, 620, 210,
    "node types            key",
    "(:Movie)              movie_id      9,742\n"
    "(:User)               user_id         610\n"
    "(:Genre)              name             19\n"
    "(:Tag)                name              0\n"
    "(:CineRun)            none — append-only audit",
    ORANGE)

NEW += panel(
    -580, Y2, 700, 190,
    "edge types",
    "(:User)-[:RATED {stars}]->(:Movie)      100,836\n"
    "(:Movie)-[:IN_GENRE]->(:Genre)           22,050\n"
    "(:Movie)-[:HAS_TAG]->(:Tag)                   0\n"
    "(:Tag)-[:ALIAS_OF]->(:Tag)                    0",
    ORANGE)

NEW += panel(
    160, Y2, 640, 210,
    "derived from it — never hand-maintained",
    "OWNED_LABELS        what rebuild may delete\n"
    "CONSTRAINTS         uniqueness → MERGE is idempotent\n"
    "RELATIONSHIP_TYPES  what `status` counts\n\n"
    "Neo4j has no DDL for node shape — a label exists\n"
    "the instant a MERGE writes one. This file is the\n"
    "only thing standing between you and drift.",
    ORANGE)

# ==========================================================================
# 3 · CONTEXT PER AGENT — below the pipeline
# ==========================================================================
Y3 = 4700
NEW.append(text(-1240, Y3 - 46,
                "WHAT EACH AGENT ACTUALLY RECEIVES — assembled fresh, discarded after", BLUE, 24))

NEW += panel(
    -1240, Y3, 620, 230,
    "AGENT 1 · interpreter",
    "system:  INTERPRETER_SYSTEM\n"
    "system:  recalled facts (Mem0)      ← only if any\n"
    "human:   your raw words\n\n"
    "then it PULLS, itself:\n"
    "  Postgres  ILIKE for named titles\n"
    "  pgvector  cosine on mood_text, floor 0.62",
    BLUE)

NEW += panel(
    -580, Y3, 480, 230,
    "AGENT 2 · recommender",
    "NO PROMPT AT ALL.\n\n"
    "receives:  4 integers (movie_ids)\n"
    "passes them as Cypher parameters\n\n"
    "the Cypher is a fixed constant —\n"
    "the agent fills in $movie_id, nothing more.",
    BLUE)

NEW += panel(
    -60, Y3, 700, 230,
    "AGENT 3 · critic",
    "system:  CRITIC_SYSTEM (never invent a number)\n"
    "human:   your query + mood_text\n"
    "         + known facts\n"
    "         + up to 20 candidate rows WITH the numbers\n\n"
    "the model is HANDED the figures rather than\n"
    "fetching them — which is what makes honesty checkable.",
    BLUE)

NEW.append(text(-1240, Y3 + 260,
                "No agent reads the conversation transcript. Cross-turn context comes from Mem0, "
                "not from messages.", GREY, 18))

# ==========================================================================
# 4 · WHAT A QUERY NEVER TOUCHES
# ==========================================================================
Y4 = 5020
NEW += panel(
    -1240, Y4, 760, 250,
    "A QUERY NEVER WRITES TO",
    "movies · ratings · tags        the domain\n"
    "movie_vectors                  9,742 embeddings\n"
    "Neo4j                          every node, every edge\n\n"
    "Ask the same question a thousand times and all\n"
    "three are byte-identical afterwards. They change\n"
    "only when YOU run load / embed / graph build.",
    RED)

NEW += panel(
    -440, Y4, 700, 250,
    "A QUERY ALWAYS WRITES TO",
    "checkpoints        5 rows, one per super-step\n"
    "user_memory        semantic facts, reconciled\n"
    "episodes + seeds + candidates\n\n"
    "and, only when you ask:\n"
    "episode_feedback   liked / disliked / watched / skipped",
    GREEN)

NEW += panel(
    300, Y4, 460, 250,   # stops short of x=780 so the ontology column stays clear
    "WHY THE SPLIT IS LOAD-BEARING",
    "Neo4j is a PROJECTION of Postgres — true only\n"
    "while nothing writes a fact into it that Postgres\n"
    "does not already hold.\n\n"
    "Write a user preference into the graph and\n"
    "`graph rebuild` deletes it. No error. No warning.\n"
    "So everything learned goes to memory instead.",
    GREY)

# ==========================================================================
# 5 · THE EVAL LOOP — how a failure becomes a fix
# ==========================================================================
Y5 = 5420
NEW.append(text(-1240, Y5 - 46,
                "THE EVAL LOOP — manual on purpose, and here is why", VIOLET, 24))

NEW += panel(-1240, Y5, 300, 130, "1 · RUN",
             "cinegraph eval local\n9 cases × 7 evaluators\n= 63 assertions", VIOLET, 20, 16)
NEW += arrow(-930, Y5 + 65, -830, Y5 + 65, VIOLET)

NEW += panel(-820, Y5, 380, 130, "2 · DIAGNOSE",
             "every evaluator returns a\nCOMMENT, not just a score —\n"
             "it tells you what it saw", VIOLET, 20, 16)
NEW += arrow(-430, Y5 + 65, -330, Y5 + 65, VIOLET)

NEW += panel(-320, Y5 - 30, 420, 190, "3 · JUDGE",
             "seed_relevance 0.0\n  none of ['WALL'] in seeds\n"
             "  ['Blade Runner 2049','A.I.',\n   'Moon','Blade Runner']\n\n"
             "Is the CODE wrong, or the TEST?", GREY, 20, 16)

NEW += arrow(110, Y5 + 20, 250, Y5 - 20, RED, lab="code wrong")
NEW += arrow(110, Y5 + 110, 250, Y5 + 150, GREEN, lab="test wrong")

NEW += panel(260, Y5 - 80, 420, 110, "FIX THE PIPELINE",
             "prompt · threshold · retrieval", RED, 20, 16)
NEW += panel(260, Y5 + 120, 420, 120, "FIX THE FIXTURE",
             "one gold title measured the\nfixture, not the retriever", GREEN, 20, 16)

# the loop back
NEW += arrow(470, Y5 - 90, -1090, Y5 - 20, VIOLET, dashed=True, lab="re-run")

NEW += panel(-1240, Y5 + 260, 700, 190,
             "WHY THERE IS NO AUTO-FIX LOOP",
             "An agent whose only goal is a green suite will\n"
             "loosen the assertion — the exact wrong call I\n"
             "nearly made on 'lonely robot in a wasteland'.\n\n"
             "Deciding which of the two boxes above applies\n"
             "is judgement, and it is the whole value of the\n"
             "eval. A green suite measuring nothing is worse\n"
             "than a red one.",
             GREY)

NEW += panel(-500, Y5 + 260, 620, 190,
             "IF YOU DID BUILD ONE — the guard rails",
             "· never let it edit evals.py, only the pipeline\n"
             "· cap the iterations, diff every change\n"
             "· log each attempt as an episode\n\n"
             "Both halves already exist here: evaluators that\n"
             "explain themselves, and a provenance-stamped\n"
             "ledger to record what was tried.",
             VIOLET)

# ==========================================================================
# merge and write
# ==========================================================================
docs = pathlib.Path(__file__).parent
scene = json.loads((docs / "Latest.excalidraw").read_text(encoding="utf-8"))
before = len(scene["elements"])
scene["elements"] = scene["elements"] + NEW

out = docs / "Latest-detailed.excalidraw"
out.write_text(json.dumps(scene, indent=1), encoding="utf-8")
print(f"kept {before} hand-placed elements, added {len(NEW)} -> {len(scene['elements'])}")
print(f"wrote {out}")
