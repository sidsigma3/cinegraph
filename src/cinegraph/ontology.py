"""The ontology — one declarative place, instead of five implicit ones.

Neo4j has no DDL for node structure. There is no `CREATE NODE TYPE Movie`; a
label springs into existence the instant a MERGE writes one. So in a property
graph the schema is always *emergent from imperative code* unless you add a
layer like this on top.

Before this module existed, the ontology was spread across:

    graph.py    OWNED_LABELS      the vocabulary
    graph.py    CONSTRAINTS       the identity rules
    graph.py    the MERGE calls   the actual shape
    resolve.py  more MERGE calls  Tag, HAS_TAG and ALIAS_OF, added later
    graph.py    stats()           a hand-maintained list of what to count

…and they had already drifted: four relationship types are written, but
stats() only ever counted two, so every HAS_TAG and ALIAS_OF edge was
invisible in `cinegraph status`.

Everything is derived from NODES and EDGES below. Adding a type is one entry
here, and the constraint list, the delete scope and the reporting all follow.

This describes the GRAPH projection. The relational source of truth has real
declarative DDL already — see SCHEMA_SQL in db.py.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NodeType:
    label: str
    key: str | None          # the property that makes two nodes the same node
    properties: tuple[str, ...]
    created_by: str          # module that writes it
    note: str = ""


@dataclass(frozen=True)
class EdgeType:
    type: str
    start: str
    end: str
    properties: tuple[str, ...]
    created_by: str
    note: str = ""


# --------------------------------------------------------------------------
# node types
# --------------------------------------------------------------------------

NODES: tuple[NodeType, ...] = (
    NodeType(
        label="Movie",
        key="movie_id",
        properties=("movie_id", "title", "year"),
        created_by="graph.build",
        note="projected from cinegraph.movies — never authored directly",
    ),
    NodeType(
        label="User",
        key="user_id",
        properties=("user_id",),
        created_by="graph.build",
        note="identity only; every fact about a user lives on its RATED edges",
    ),
    NodeType(
        label="Genre",
        key="name",
        properties=("name",),
        created_by="graph.build",
        note="the pipe-joined genres column, split into shared nodes — "
             "19 of them, and this sharing is where traversal comes from",
    ),
    NodeType(
        label="Tag",
        key="name",
        properties=("name", "n_uses", "canonical"),
        created_by="resolve.push_to_graph",
        note="the only node type whose existence depends on a pgvector judgement",
    ),
    NodeType(
        label="CineRun",
        key=None,  # append-only audit trail: every build is a distinct node
        properties=("started_at", "finished_at", "status", "row_count"),
        created_by="graph.build",
        note="NOT :Run — CareerPilot owns that label in this shared Aura instance",
    ),
)


# --------------------------------------------------------------------------
# edge types
# --------------------------------------------------------------------------

EDGES: tuple[EdgeType, ...] = (
    EdgeType(
        type="RATED",
        start="User",
        end="Movie",
        properties=("stars",),
        created_by="graph.build",
        note="100,836 of them; the score lives on the edge, not on either node",
    ),
    EdgeType(
        type="IN_GENRE",
        start="Movie",
        end="Genre",
        properties=(),
        created_by="graph.build",
        note="what a filterable string becomes once it is traversable",
    ),
    EdgeType(
        type="HAS_TAG",
        start="Movie",
        end="Tag",
        properties=(),
        created_by="resolve.push_to_graph",
    ),
    EdgeType(
        type="ALIAS_OF",
        start="Tag",
        end="Tag",
        properties=(),
        created_by="resolve.push_to_graph",
        note="'scifi' -> 'sci-fi'. Queries hop this 0..1 times so variants match",
    ),
)


# --------------------------------------------------------------------------
# everything below is derived — do not hand-maintain
# --------------------------------------------------------------------------

BY_LABEL = {n.label: n for n in NODES}
BY_TYPE = {e.type: e for e in EDGES}

#: Labels this project owns. `graph.rebuild` will not delete anything else.
OWNED_LABELS: list[str] = [n.label for n in NODES]

#: Relationship types this project writes — what `stats()` should count.
RELATIONSHIP_TYPES: list[str] = [e.type for e in EDGES]

#: Uniqueness constraints, one per node type that has a key. These are what
#: make MERGE mean "find or create" rather than "create another", so the build
#: must run them before any data.
CONSTRAINTS: list[str] = [
    f"create constraint cine_{n.label.lower()}_{n.key} if not exists "
    f"for (x:{n.label}) require x.{n.key} is unique"
    for n in NODES
    if n.key
] + [
    "create index cine_movie_title if not exists for (m:Movie) on (m.title)",
]


def describe() -> str:
    """Render the ontology as text — `cinegraph ontology`."""
    lines = ["NODES"]
    for n in NODES:
        key = f"key={n.key}" if n.key else "no key (append-only)"
        lines.append(f"  (:{n.label})  {key}")
        lines.append(f"      properties  {', '.join(n.properties)}")
        lines.append(f"      written by  {n.created_by}")
        if n.note:
            lines.append(f"      note        {n.note}")
    lines.append("")
    lines.append("EDGES")
    for e in EDGES:
        props = f" {{{', '.join(e.properties)}}}" if e.properties else ""
        lines.append(f"  (:{e.start})-[:{e.type}{props}]->(:{e.end})")
        lines.append(f"      written by  {e.created_by}")
        if e.note:
            lines.append(f"      note        {e.note}")
    return "\n".join(lines)
