"""Generate the CineGraph architecture as an Excalidraw scene.

Drawn in the style already used on the board: hand-drawn font, transparent
fills, rounded rectangles, blue #1971c2 for the pipeline, red #e03131 for the
user, and DB cylinders built from two ellipses plus side lines.

    uv run python docs/make_excalidraw.py
    -> docs/cinegraph-architecture.excalidraw   (Excalidraw: File > Open)
"""

from __future__ import annotations

import json
import pathlib

BLUE = "#1971c2"      # the serving pipeline
RED = "#e03131"       # the user
GREEN = "#2f9e44"     # writes / memory
ORANGE = "#e8590c"    # the build path
GREY = "#5c5f66"

FONT = 5              # Excalifont — matches the rest of the board
_seq = [0]


def _base(kind: str, x: float, y: float, w: float, h: float, stroke: str, **kw) -> dict:
    _seq[0] += 1
    el = {
        "id": f"cg{_seq[0]:04d}",
        "type": kind,
        "x": x, "y": y, "width": w, "height": h,
        "angle": 0,
        "strokeColor": stroke,
        "backgroundColor": kw.pop("bg", "transparent"),
        "fillStyle": "solid",
        "strokeWidth": kw.pop("strokeWidth", 2),
        "strokeStyle": kw.pop("strokeStyle", "solid"),
        "roughness": 1,
        "opacity": 100,
        "groupIds": [],
        "frameId": None,
        "roundness": {"type": 3} if kind == "rectangle" else None,
        "seed": 1000 + _seq[0] * 7,
        "version": 1,
        "versionNonce": 2000 + _seq[0] * 13,
        "isDeleted": False,
        "boundElements": None,
        "updated": 1,
        "link": None,
        "locked": False,
    }
    el.update(kw)
    return el


def rect(x, y, w, h, stroke=BLUE, **kw):
    return _base("rectangle", x, y, w, h, stroke, **kw)


def text(x, y, body, stroke=BLUE, size=20, align="left"):
    lines = body.split("\n")
    w = max(len(line) for line in lines) * size * 0.52
    h = len(lines) * size * 1.25
    el = _base("text", x, y, w, h, stroke)
    el.update({
        "text": body, "originalText": body,
        "fontSize": size, "fontFamily": FONT,
        "textAlign": align, "verticalAlign": "top",
        "containerId": None, "lineHeight": 1.25,
    })
    return el


def label(x, y, w, h, body, stroke=BLUE, size=20, **kw):
    """A box with centred text — returns both elements."""
    box = rect(x, y, w, h, stroke, **kw)
    lines = body.split("\n")
    th = len(lines) * size * 1.25
    tw = max(len(line) for line in lines) * size * 0.52
    txt = text(x + (w - tw) / 2, y + (h - th) / 2, body, stroke, size, "center")
    return [box, txt]


def arrow(x1, y1, x2, y2, stroke=BLUE, dashed=False, label_text=None, size=16):
    el = _base("arrow", x1, y1, x2 - x1, y2 - y1, stroke,
               strokeStyle="dashed" if dashed else "solid")
    el.update({
        "points": [[0, 0], [x2 - x1, y2 - y1]],
        "lastCommittedPoint": None,
        "startBinding": None, "endBinding": None,
        "startArrowhead": None, "endArrowhead": "arrow",
        "elbowed": False,
    })
    out = [el]
    if label_text:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        out.append(text(mx - len(label_text) * size * 0.26, my - 26, label_text, stroke, size))
    return out


def cylinder(x, y, w, h, title, stroke=BLUE, size=18):
    """A database drum: top ellipse, side lines, bottom ellipse, caption."""
    lid = 18
    els = [
        _base("ellipse", x, y, w, lid, stroke, bg="#ffffff"),
        _base("line", x, y + lid / 2, 0, h - lid, stroke) | {
            "points": [[0, 0], [0, h - lid]], "lastCommittedPoint": None,
            "startBinding": None, "endBinding": None,
            "startArrowhead": None, "endArrowhead": None, "elbowed": False},
        _base("line", x + w, y + lid / 2, 0, h - lid, stroke) | {
            "points": [[0, 0], [0, h - lid]], "lastCommittedPoint": None,
            "startBinding": None, "endBinding": None,
            "startArrowhead": None, "endArrowhead": None, "elbowed": False},
        _base("ellipse", x, y + h - lid, w, lid, stroke, bg="#ffffff"),
    ]
    lines = title.split("\n")
    tw = max(len(line) for line in lines) * size * 0.52
    els.append(text(x + (w - tw) / 2, y + h + 8, title, stroke, size, "center"))
    return els


# ==========================================================================
# layout
# ==========================================================================

E: list[dict] = []

# ---- title ---------------------------------------------------------------
E.append(text(-1240, 2860, "CineGraph — one query, three stores, three agents", BLUE, 34))
E.append(text(-1240, 2910,
              "knowledge is READ-ONLY at query time · only memory grows", GREY, 18))

# ---- BUILD PATH (runs on command, not per query) -------------------------
E.append(text(-1240, 3000, "BUILD — runs only when you say so", ORANGE, 20))
E += label(-1240, 3040, 210, 78, "MovieLens\n4 CSV files", ORANGE)
E += arrow(-1020, 3079, -900, 3079, ORANGE, label_text="load.py")
E += label(-900, 3030, 300, 98, "POSTGRES\nSOURCE OF TRUTH\n9,742 · 100,836 · 3,683", ORANGE)
E += arrow(-590, 3060, -430, 3040, ORANGE, label_text="embed.py")
E += arrow(-590, 3100, -430, 3140, ORANGE, label_text="graph.py")
E += label(-430, 3000, 300, 70, "pgvector\n9,742 embeddings", ORANGE)
E += label(-430, 3110, 300, 70, "Neo4j\n10,371 nodes · 122,886 edges", ORANGE)
E.append(text(-120, 3050,
              "both are PROJECTIONS —\ndelete either and one command\nrebuilds it from Postgres",
              GREY, 17))

# ---- THE THREE STORES ----------------------------------------------------
E += cylinder(-700, 3400, 190, 120, "pgvector\nMEANING", BLUE)
E += cylinder(-60, 3400, 190, 120, "Neo4j\nCONNECTIONS", BLUE)
E += cylinder(590, 3400, 190, 120, "Postgres\nFACTS", BLUE)

# read arrows: each agent pulls from exactly one store
E += arrow(-560, 3820, -600, 3560, BLUE, label_text="READ")
E += arrow(80, 3820, 40, 3560, BLUE, label_text="READ")
E += arrow(730, 3820, 690, 3560, BLUE, label_text="READ")

# ---- THE SERVING PIPELINE ------------------------------------------------
E += label(-1240, 3830, 210, 92, "You\nquery", RED)
E += arrow(-1020, 3876, -880, 3876, RED)

E += label(-880, 3820, 300, 150,
           "AGENT 1\nINTERPRETER\n\nwords → seed films\nLLM + pgvector", BLUE)
E += arrow(-570, 3895, -430, 3895, BLUE, label_text="4 seeds")

E += label(-430, 3820, 300, 150,
           "AGENT 2\nRECOMMENDER\n\n2-hop traversal\nNO LLM CALL", BLUE)
E += arrow(-120, 3895, 20, 3895, BLUE, label_text="40 candidates")

E += label(20, 3820, 300, 150,
           "AGENT 3\nCRITIC\n\nfilter, then write\nLLM + Postgres", BLUE)
E += arrow(330, 3895, 470, 3895, BLUE)
E += label(470, 3830, 230, 130, "5 picks\nwith real\nnumbers", RED)

# conditional edge
E += arrow(-730, 3975, -730, 4090, GREY, dashed=True)
E += label(-880, 4090, 300, 68, "no seeds → give up honestly", GREY, strokeStyle="dashed")

# ---- MEMORY --------------------------------------------------------------
E.append(text(-1240, 4270, "MEMORY — this is the only thing a query changes", GREEN, 20))

E += cylinder(-880, 4330, 210, 110, "user_memory\nSEMANTIC · Mem0", GREEN)
E += cylinder(-380, 4330, 210, 110, "episodes\nEPISODIC · ledger", GREEN)
E += cylinder(120, 4330, 210, 110, "checkpoints\nTRANSCRIPT", GREEN)

E += arrow(-790, 4330, -760, 3975, GREEN, dashed=True, label_text="recall")
E += arrow(140, 3975, -230, 4330, GREEN, label_text="WRITE: what happened")
E += arrow(600, 3960, -700, 4330, GREEN, dashed=True, label_text="extract facts")

E.append(text(400, 4340,
              "every query WRITES here\nand READS more next turn\n→ context compounds",
              GREEN, 17))

# ---- the one rule --------------------------------------------------------
E += label(590, 3000, 430, 190,
           "THE ONE RULE\n\nOnly Postgres holds facts.\npgvector and Neo4j are\ndisposable projections.\n\nWrite a fact into Neo4j and\nrebuild silently deletes it.",
           GREY)

scene = {
    "type": "excalidraw",
    "version": 2,
    "source": "cinegraph",
    "elements": E,
    "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"},
    "files": {},
}

out = pathlib.Path(__file__).with_name("cinegraph-architecture.excalidraw")
out.write_text(json.dumps(scene, indent=1), encoding="utf-8")
print(f"wrote {out}  ({len(E)} elements)")
