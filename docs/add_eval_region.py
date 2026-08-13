"""Draw HOW the Langfuse loop is actually wired, under the CineGraph Ops box.

The Ops region already shows the loop as a concept: TRACE -> EVAL / OBSERVE ->
DIAGNOSE -> GATE -> RELEASE. That is the right shape, but it does not say which
function does which part, and the interesting detail is exactly there:

    the run is traced LIVE, the verdict is written back AFTERWARDS against the
    same trace id — which is what makes Langfuse an eval loop and not a viewer.

The other thing worth drawing is the cost asymmetry. `eval local` re-runs nine
fixed cases at two model calls each. `eval ledger` scores what users actually
asked, reading rows the ledger already stored, for no model calls at all. On a
free tier that is the difference between evaluating once a day and evaluating
every run.

Re-runnable: strips its own `evl*` elements first, so running it twice changes
nothing. It touches no element it did not create — the Ops box is not resized.

    uv run python docs/add_eval_region.py
"""

from __future__ import annotations

import json
import pathlib

VIOLET = "#6741d9"      # matches the Ops container it sits under
GREY = "#5c5f66"
GREEN = "#2f9e44"
ORANGE = "#e8590c"
RED = "#e03131"

FONT = 5
PREFIX = "evl"
_seq = [0]

# The drawing helpers are duplicated from add_mcp_region.py rather than shared.
# Each script owns one region and one id prefix; a shared module would have to
# carry the prefix as state, and these are meant to be readable on their own.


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
        "seed": 41000 + _seq[0] * 7, "version": 1, "versionNonce": 42000 + _seq[0] * 13,
        "isDeleted": False, "boundElements": None, "updated": 1,
        "link": None, "locked": False,
    }
    el.update(kw)
    return el


def rect(x, y, w, h, stroke=VIOLET, **kw):
    return _base("rectangle", x, y, w, h, stroke, **kw)


def text(x, y, body, stroke=VIOLET, size=16, align="left"):
    lines = body.split("\n")
    el = _base("text", x, y, max(len(l) for l in lines) * size * 0.52,
               len(lines) * size * 1.25, stroke)
    el.update({"text": body, "originalText": body, "fontSize": size,
               "fontFamily": FONT, "textAlign": align, "verticalAlign": "top",
               "containerId": None, "lineHeight": 1.25})
    return el


def node(cx, y, w, h, body, stroke=VIOLET, size=13, **kw):
    x = cx - w / 2
    lines = body.split("\n")
    th, tw = len(lines) * size * 1.25, max(len(l) for l in lines) * size * 0.52
    return [rect(x, y, w, h, stroke, **kw),
            text(x + (w - tw) / 2, y + (h - th) / 2, body, stroke, size, "center")]


def arrow(x1, y1, x2, y2, stroke=VIOLET, dashed=False, lab=None, size=12):
    el = _base("arrow", x1, y1, x2 - x1, y2 - y1, stroke,
               strokeStyle="dashed" if dashed else "solid")
    el.update({"points": [[0, 0], [x2 - x1, y2 - y1]], "lastCommittedPoint": None,
               "startBinding": None, "endBinding": None,
               "startArrowhead": None, "endArrowhead": "arrow", "elbowed": False})
    out = [el]
    if lab:
        out.append(text((x1 + x2) / 2 - len(lab) * size * 0.26,
                        (y1 + y2) / 2 - 22, lab, stroke, size))
    return out


E: list[dict] = []

# the free strip between the Ops container (ends y 7494) and the rules row (7850)
Y = 7552
H = 238
CX = (1830, 2260, 2690, 3120)     # four stages, 350 wide, 80 apart

E.append(text(1655, 7503, "HOW THAT LOOP IS ACTUALLY WIRED", VIOLET, 20))

# --- 1 · write, while the run happens ------------------------------------
E += node(CX[0], Y, 350, H,
          "1 · WRITE          during the run\n\n"
          "observability.turn()\n   ONE root span for the whole turn\n"
          "observability.span()\n   wraps each psycopg / neo4j call\n\n"
          "current_trace_id() -> episodes.trace_id\n"
          "captured live; it cannot be\nworked out afterwards", VIOLET)

E += arrow(2005, Y + 119, 2085, Y + 119, GREY)

# --- 2 · read the distribution -------------------------------------------
E += node(CX[1], Y, 350, H,
          "2 · READ           any time after\n\n"
          "python -m cinegraph.traces\n"
          "   --gaps     self time nothing explains\n"
          "   --turns    slowest whole turns\n"
          "   --errors   level != DEFAULT\n\n"
          "p50 / p95 across MANY runs.\nThe UI shows you one.", GREY)

E += arrow(2435, Y + 119, 2515, Y + 119, GREY)

# --- 3 · judge, from the ledger, for free --------------------------------
E += node(CX[2], Y, 350, H,
          "3 · SCORE          no model calls\n\n"
          "cinegraph eval ledger\n\n"
          "reads the episode: final, trace,\nseeds, the exact candidate rows\n"
          "-> 5 evaluators, deterministic\n\n"
          "ZERO Gemini quota", GREEN)

E += arrow(2865, Y + 119, 2945, Y + 119, GREY)

# --- 4 · attach the verdict to the run -----------------------------------
E += node(CX[3], Y, 350, H,
          "4 · ATTACH         back to the trace\n\n"
          "create_score(trace_id=...)\n\n"
          "the verdict lands ON the run\nthat produced it\n\n"
          "filter Langfuse to score = 0\n--failures shows the same locally", ORANGE)

# the loop closes: scores go back up into the Ops loop that reads them
E += arrow(3120, Y, 3120, 7498, ORANGE, dashed=True, lab="the loop closes")
E += arrow(2100, 7498, 1900, Y - 4, VIOLET, dashed=True)

# --- the cost asymmetry, which is the whole reason ledger mode exists -----
E.append(text(1655, Y + H + 12,
              "eval local   9 fixed cases x 2 model calls   ·   "
              "eval ledger   every real run x 0 model calls", GREY, 13))
E.append(text(1655, Y + H + 32,
              "2 of the 7 evaluators need to know what a query DESERVED "
              "(gate, seed_relevance) — excluded here rather than passing trivially",
              RED, 13))


def apply(scene: dict) -> dict:
    kept = [e for e in scene["elements"] if not str(e.get("id", "")).startswith(PREFIX)]
    scene["elements"] = kept + E
    return scene


if __name__ == "__main__":
    target = pathlib.Path(__file__).parent / "Latest-detailed.excalidraw"
    scene = json.loads(target.read_text(encoding="utf-8"))
    before = len(scene["elements"])
    kept = len([e for e in scene["elements"]
                if not str(e.get("id", "")).startswith(PREFIX)])
    scene = apply(scene)
    target.write_text(json.dumps(scene, indent=1), encoding="utf-8")
    print(f"kept {kept} existing elements (dropped {before - kept} from a previous "
          f"run), added {len(E)} -> {len(scene['elements'])}")
