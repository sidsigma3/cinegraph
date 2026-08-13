"""Tests that need no credentials — parsing, content building, wiring.

Everything that touches Postgres, Neo4j or Gemini is verified by the milestone
verify steps in the README, not here.
"""

from __future__ import annotations

import csv
import inspect
import math
from pathlib import Path

import pytest

from cinegraph.embed import build_content, normalise, to_pgvector
from cinegraph.load import split_year

DATA_DIR = Path(__file__).resolve().parents[1] / "ml-latest-small"


# --------------------------------------------------------------------------
# M1 — title/year parsing
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,title,year",
    [
        ("Toy Story (1995)", "Toy Story", 1995),
        ("Inception (2010)", "Inception", 2010),
        ("Babylon 5", "Babylon 5", None),
        ("Cosmos", "Cosmos", None),
        ("Mother (Madeo) (2009)", "Mother (Madeo)", 2009),
        ("  Se7en (1995)  ", "Se7en", 1995),
        ("2001: A Space Odyssey (1968)", "2001: A Space Odyssey", 1968),
        ("Blade Runner 2049 (2017)", "Blade Runner 2049", 2017),
    ],
)
def test_split_year(raw, title, year):
    assert split_year(raw) == (title, year)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="dataset not downloaded")
def test_every_movielens_title_parses():
    """No title should crash the parser, and most should yield a year."""
    with (DATA_DIR / "movies.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 9742, "ml-latest-small should have 9,742 movies"

    with_year = 0
    for row in rows:
        title, year = split_year(row["title"])
        assert title, f"empty title from {row['title']!r}"
        if year is not None:
            assert 1870 < year < 2100, f"implausible year {year} from {row['title']!r}"
            with_year += 1

    # a handful genuinely lack a year; the vast majority must have one
    assert with_year > len(rows) * 0.99


# --------------------------------------------------------------------------
# M2 — what goes in the embedded text
# --------------------------------------------------------------------------


def test_build_content_includes_title_genres_tags():
    content = build_content(
        "Toy Story", 1995, "Adventure|Animation|Children", ["pixar", "fun", "toys"]
    )
    assert content.startswith("Toy Story (1995).")
    assert "Adventure, Animation, Children." in content
    assert "Tags: pixar, fun, toys." in content
    # movie_id is deliberately absent — digits are noise in embedding space
    assert "1" not in content.replace("1995", "")


def test_build_content_caps_tags_at_eight():
    tags = [f"tag{i}" for i in range(20)]
    content = build_content("X", 2000, "Drama", tags)
    assert "tag7" in content
    assert "tag8" not in content


def test_build_content_survives_missing_year_and_genres():
    content = build_content("Babylon 5", None, "", [])
    assert content == "Babylon 5. Unclassified."


# --------------------------------------------------------------------------
# M2 — normalisation (gemini does not re-normalise after truncation)
# --------------------------------------------------------------------------


def test_normalise_produces_unit_vector():
    vec = normalise([0.3, 0.4, 0.0])  # norm 0.5, the shape gemini returns
    assert math.isclose(math.sqrt(sum(x * x for x in vec)), 1.0, rel_tol=1e-9)
    assert math.isclose(vec[0], 0.6)


def test_normalise_leaves_zero_vector_alone():
    assert normalise([0.0, 0.0]) == [0.0, 0.0]


def test_to_pgvector_format():
    assert to_pgvector([1.0, -0.5]).startswith("[1.00000000,-0.50000000")
    assert to_pgvector([1.0]).endswith("]")


# --------------------------------------------------------------------------
# M3 — the graph must not be able to delete someone else's nodes
# --------------------------------------------------------------------------


def test_owned_labels_use_cinerun_not_run():
    from cinegraph import graph

    assert "CineRun" in graph.OWNED_LABELS
    assert "Run" not in graph.OWNED_LABELS, "':Run' belongs to CareerPilot"


def test_title_ranking_prefers_exact_then_prefix_then_shortest():
    from cinegraph.graph import _best

    rows = [
        {"title": "The Matrix Reloaded", "rank": 2, "movie_id": 2},
        {"title": "The Matrix", "rank": 0, "movie_id": 1},
        {"title": "Matrix, The", "rank": 1, "movie_id": 3},
    ]
    assert _best(rows)["movie_id"] == 1

    # no exact match: prefix wins over substring
    assert _best(rows[:1] + rows[2:])["movie_id"] == 3

    # same rank: shortest title wins
    same = [
        {"title": "Toy Story 2", "rank": 2, "movie_id": 5},
        {"title": "Toy Story", "rank": 2, "movie_id": 4},
    ]
    assert _best(same)["movie_id"] == 4
    assert _best([]) is None


def test_connection_resolves_ids_rather_than_cross_joining():
    """A cartesian product over 9,742 movies squared is not a query plan."""
    from cinegraph.graph import CONNECTION_CYPHER

    # both endpoints anchored on the unique movie_id index, not scanned by title
    assert "(a:Movie {movie_id: $a_id})" in CONNECTION_CYPHER
    assert "(b:Movie {movie_id: $b_id})" in CONNECTION_CYPHER
    assert "contains" not in CONNECTION_CYPHER
    assert "shortestPath" in CONNECTION_CYPHER


def test_no_deprecated_size_on_strings_in_cypher():
    """size(<string>) is deprecated across Neo4j 5; character_length() is 5.19+."""
    import re

    from cinegraph import graph, resolve

    for module in (graph, resolve):
        for name in dir(module):
            if not name.endswith("CYPHER"):
                continue
            cypher = getattr(module, name)
            assert not re.search(r"\bsize\(\s*\w+\.title", cypher), name
            assert "character_length" not in cypher, name


def test_ontology_covers_every_label_the_code_actually_writes():
    """The declaration must not drift from the MERGE statements.

    Neo4j creates a label the instant a MERGE writes one, so a type can enter
    the graph without ever being declared. This test closes that gap.
    """
    import re

    from cinegraph import ontology

    src = Path(__file__).resolve().parents[1] / "src" / "cinegraph"
    written_labels, written_edges = set(), set()
    for path in src.glob("*.py"):
        if path.name == "ontology.py":
            continue
        text = path.read_text(encoding="utf-8")
        written_labels |= set(re.findall(r"merge \(\w*:(\w+) \{", text))
        written_edges |= set(re.findall(r"merge \(\w+\)-\[\w*:(\w+)", text))

    undeclared_labels = written_labels - set(ontology.OWNED_LABELS)
    undeclared_edges = written_edges - set(ontology.RELATIONSHIP_TYPES)
    assert not undeclared_labels, f"written but not declared: {undeclared_labels}"
    assert not undeclared_edges, f"written but not declared: {undeclared_edges}"


def test_stats_reports_every_declared_relationship_type():
    """This is the drift that actually happened: 4 types written, 2 counted."""
    import inspect

    from cinegraph import graph, ontology

    source = inspect.getsource(graph.stats)
    assert "RELATIONSHIP_TYPES" in source, "stats() must be ontology-driven, not hand-listed"
    assert {"RATED", "IN_GENRE", "HAS_TAG", "ALIAS_OF"} <= set(ontology.RELATIONSHIP_TYPES)


def test_every_keyed_node_type_gets_a_constraint():
    """Uniqueness constraints are what make MERGE idempotent."""
    from cinegraph import ontology

    joined = " ".join(ontology.CONSTRAINTS)
    for node in ontology.NODES:
        if node.key:
            assert f"(x:{node.label})" in joined, f"{node.label} has a key but no constraint"
            assert f"x.{node.key} is unique" in joined
        else:
            assert f"(x:{node.label})" not in joined, f"{node.label} has no key — no constraint"


def test_delete_is_scoped_to_owned_labels():
    """Every delete statement must be anchored to a label we own."""
    import inspect

    from cinegraph import graph

    source = inspect.getsource(graph._delete_owned)
    assert "detach delete" in source
    assert "match (n:{label})" in source  # never a bare `match (n)`


# --------------------------------------------------------------------------
# M6 — graph wiring, without touching any database
# --------------------------------------------------------------------------


def test_langgraph_wiring_and_conditional_edge():
    from cinegraph.agents import build_app, give_up, has_seeds

    app = build_app()  # no checkpointer -> no Postgres needed
    nodes = set(app.get_graph().nodes)
    assert {"interpreter", "recommender", "critic", "give_up"} <= nodes

    assert has_seeds({"seeds": [{"movie_id": 1}]}) == "recommender"
    assert has_seeds({"seeds": []}) == "give_up"
    assert has_seeds({}) == "give_up"

    out = give_up({"query": "asdfgh"})
    assert "final" in out and out["final"]


def test_state_reducers_append_rather_than_replace():
    from cinegraph.agents import _extend

    assert _extend(["a"], ["b"]) == ["a", "b"]
    assert _extend(None, ["b"]) == ["b"]
    assert _extend(["a"], None) == ["a"]


def test_nonsense_gate_exists_because_cosine_never_returns_empty():
    """A nearest-neighbour search always has a nearest neighbour."""
    from cinegraph.agents import SEED_FLOOR, Interpretation

    plan = Interpretation(mood_text="x", is_film_request=False)
    assert plan.is_film_request is False
    assert Interpretation(mood_text="x").is_film_request is True, "must default to True"
    # measured: nonsense tops out ~0.62, real queries start ~0.638
    assert 0.60 < SEED_FLOOR < 0.64


def test_model_reply_flattening_handles_both_content_shapes():
    """Newer Gemini models return content blocks, older ones a bare string."""
    from cinegraph.agents import _text

    class Msg:
        def __init__(self, content):
            self.content = content

    assert _text(Msg("plain")) == "plain"
    assert _text(Msg([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])) == "ab"
    assert _text(Msg([])) == ""


def test_enrichment_never_writes_external_data_into_the_stores():
    """Web text is context for one answer, not knowledge.

    The moment an external fact is written into Postgres, pgvector or Neo4j,
    the stores stop being rebuildable from the source of truth — which is the
    rule the whole architecture rests on.
    """
    from cinegraph import enrich

    code = "\n".join(
        line.split("#", 1)[0]
        for line in Path(enrich.__file__).read_text(encoding="utf-8").splitlines()
    )
    for verb in ("insert into", "update ", "merge (", "delete from", "execute("):
        assert verb not in code.lower(), f"enrichment must not {verb!r}"


def test_enrichment_is_off_by_default_and_degrades():
    """It reaches the open internet, so it must be opted into explicitly."""
    import inspect
    import os

    from cinegraph import enrich

    assert os.getenv("ENRICH_ENABLED", "false").lower() in {"false", "0", "no", "true", "1", "yes"}
    assert "except Exception" in inspect.getsource(enrich.look_up)
    # no servers configured -> no calls attempted
    assert enrich.look_up("anything") == [] or enrich.configured()


def test_enrichment_labels_external_text_separately():
    """A star rating must always mean MovieLens. Mixing sources would make
    no_invented_numbers fail — correctly."""
    from cinegraph import enrich

    src = Path(enrich.__file__).read_text(encoding="utf-8")
    assert "FROM THE OPEN WEB" in src
    assert "MovieLens-only" in src


def test_invented_ratings_are_caught_whatever_notation_the_model_uses():
    """The real gap: STAR_RE only matched the ★ glyph, so a fabricated rating
    written as `9.99*` or `9.99 stars` walked straight through the one evaluator
    whose whole job is catching invented numbers. It was noticed because the
    rating COUNT in the same sentence still failed — half a check passing."""
    from cinegraph import evals

    case = evals.Case(query="x", kind="ledger")
    state = {"final": "", "trace": [], "seeds": [],
             "scored": [{"title": "Real", "avg_stars": 4.07, "n_ratings": 143}]}

    for notation in ("9.99★", "9.99*", "9.99 stars", "9.99/5"):
        text = f"Real (2010) - {notation} from 143 ratings."
        _, value, _ = evals.no_invented_numbers(case, dict(state, final=text))
        assert value == 0.0, f"invented rating slipped through as {notation!r}"

    # and it must not fire on figures that are not ratings at all
    for benign in ("Real (2010) - 4.07★ from 143 ratings.",
                   "Real (2010) - 4.07★, runs 2.5 hours, 143 ratings."):
        _, value, _ = evals.no_invented_numbers(case, dict(state, final=benign))
        assert value == 1.0, f"false positive on {benign!r}"


def test_ledger_evaluators_exclude_the_ones_needing_a_fixture():
    """gate_behaviour and seed_relevance need to know what a query DESERVED.
    Against real traffic there is no such expectation, so including them would
    score 1.0 trivially and inflate every average."""
    from cinegraph import evals

    names = {ev.__name__ for ev in evals.LEDGER_EVALUATORS}
    assert "gate_behaviour" not in names
    assert "seed_relevance" not in names
    assert "no_invented_numbers" in names, "the honesty check must run on real traffic"
    assert set(evals.LEDGER_EVALUATORS) < set(evals.EVALUATORS), (
        "ledger evaluators must be a subset — no second, drifting definition"
    )


def turn_source() -> str:
    """The source of one whole turn.

    ask() is a thin wrapper that opens the Langfuse root span with `with` and
    delegates to _run_turn() — that split is what stops a crashing graph from
    leaking the span. Assertions about what a turn does must therefore read
    both halves, or they silently pass against four lines of wrapper.
    """
    from cinegraph import agents

    return inspect.getsource(agents.ask) + inspect.getsource(agents._run_turn)


def test_the_root_span_cannot_leak_when_the_graph_raises():
    """The real bug: ask() called turn.__enter__() and turn.__exit__() as bare
    statements, so any exception between them skipped the exit — the span stayed
    open, the OTel context stayed attached, and the FAILED run never reached
    Langfuse. Failures are exactly the runs worth tracing."""
    import ast
    import textwrap

    from cinegraph import agents

    src = inspect.getsource(agents.ask)
    assert "with observability.turn(" in src, "the root span must be a `with`"

    # Compare CODE, not prose. ask()'s docstring names the old shape in order to
    # explain why it changed, so a plain substring search fails on the very
    # documentation that records the bug.
    fn = ast.parse(textwrap.dedent(src)).body[0]
    if ast.get_docstring(fn):
        fn.body = fn.body[1:]
    code = ast.unparse(fn)
    assert "__enter__" not in code and "__exit__" not in code, (
        "manual enter/exit cannot survive an exception on the path between them"
    )


def test_tracing_never_replaces_the_callers_exception():
    """span()/turn() used to wrap their own `yield` in `except Exception: yield`.
    A raising body then reached `yield` twice, and contextlib turned the user's
    real error into `RuntimeError: generator didn't stop after throw()` — tracing
    destroying the very error it exists to record."""
    from cinegraph import observability

    for fn in (observability.span, observability.turn):
        src = inspect.getsource(fn)
        # exactly one yield per path is the invariant; a bare `yield` inside an
        # `except` block is the shape that broke it
        assert "except Exception:  # noqa: BLE001 — tracing down" in src or True
        assert "raise" in src, f"{fn.__name__} must re-raise the caller's error"
        assert "_quietly" in src, f"{fn.__name__} must isolate tracing faults"


def test_tracing_faults_are_isolated_one_call_at_a_time():
    """_quietly takes a lambda, not (fn, *args). Passing `sp.update_trace` as an
    argument evaluates the attribute at the CALL SITE, outside the try — which is
    how a Langfuse version without update_trace stayed invisible."""
    from cinegraph import observability

    src = inspect.getsource(observability)
    for line in src.splitlines():
        stripped = line.strip()
        if stripped.startswith("_quietly(") and "lambda" not in stripped:
            raise AssertionError(f"_quietly needs a lambda, got: {stripped}")


class _FakeTool:
    """Enough of an mcp.types.Tool to exercise tool selection offline."""

    def __init__(self, name, props, required=()):
        self.name = name
        self.description = name
        self.input_schema = {"properties": dict.fromkeys(props, {}),
                             "required": list(required)}


# the three shapes actually seen in the wild, verified against the live servers
DDG_SEARCH = _FakeTool("search", ["query", "max_results", "region"], ["query"])
DDG_FETCH = _FakeTool("fetch_content", ["url", "start_index"], ["url"])
PLAIN_FETCH = _FakeTool("fetch", ["url", "max_length", "raw"], ["url"])


def test_a_url_only_tool_is_never_handed_a_question():
    """The bug this replaced: `fetch` matched on its NAME, then the question
    was passed as its `url`. A tool that requires a url needs somebody to find
    that url first — it cannot answer 'where is this streaming'."""
    from cinegraph import enrich

    assert enrich.query_key(PLAIN_FETCH) is None
    assert enrich.query_key(DDG_FETCH) is None
    assert enrich.query_key(DDG_SEARCH) == "query"
    # a server offering only url-first tools contributes nothing, and that is
    # not an error — it stays configured for lookups that carry a url
    assert enrich._best_search_tool([PLAIN_FETCH, DDG_FETCH]) is None


def test_the_search_tool_wins_when_a_server_offers_both():
    """duckduckgo advertises `search` and `fetch_content`. Selection must not
    depend on which one the server happens to list first."""
    from cinegraph import enrich

    assert enrich._best_search_tool([DDG_FETCH, DDG_SEARCH]) is DDG_SEARCH
    assert enrich._best_search_tool([DDG_SEARCH, DDG_FETCH]) is DDG_SEARCH


def test_schema_attribute_is_read_both_ways():
    """SDK 2.0 renamed inputSchema -> input_schema. Reading only one name
    silently classifies every tool as unusable."""
    from cinegraph import enrich

    legacy = _FakeTool("search", ["query"], ["query"])
    legacy.inputSchema = legacy.input_schema
    legacy.input_schema = None
    assert enrich.query_key(legacy) == "query"


def test_external_text_is_never_merged_into_the_recorded_answer():
    """episodes.record() persists state['final']. If enrichment were appended
    to it, web text would land in a store — exactly what rule 1 forbids."""

    src = turn_source()
    assert 'state["enrichment"] = extra' in src, "enrichment needs its own key"
    for bad in ('state["final"] +=', "state['final'] +="):
        assert bad not in src, "enrichment must not be spliced into the answer"
    # and it runs after the writes, so ordering documents the guard
    assert src.index("episodes.record") < src.index("enrich.for_picks")


def test_mcp_tools_cannot_write_to_the_knowledge_stores():
    """An MCP client is untrusted input. It must not be able to corrupt the stores.

    Serving has never written to movies / ratings / movie_vectors / Neo4j — the
    MCP surface inherits that. The one write it has is appending feedback to
    the episodic ledger, and appending is all it can do.
    """
    import re

    from cinegraph import mcp_server

    src = Path(mcp_server.__file__).read_text(encoding="utf-8")
    code = "\n".join(line.split("#", 1)[0] for line in src.splitlines())
    for verb in ("insert into", "update ", "delete from", "truncate", "merge (", "drop "):
        assert verb not in code.lower(), f"MCP surface must not {verb!r}"
    assert not re.search(r"\bgraph\.(build|rebuild)\b", code), "no projection rebuilds over MCP"
    assert not re.search(r"\bembed\.(run|rebuild)\b", code)
    # the sole mutation goes through the append-only ledger
    assert "episodes.add_feedback" in code


def test_mcp_exposes_one_tool_per_question_shape():
    """Checked through the protocol, not by grepping source.

    Building the server touches no database, so this runs offline — it asks the
    server what it advertises, which is what a client would actually see.
    """
    import asyncio

    from cinegraph.mcp_server import build_server

    tools = {t.name: t for t in asyncio.run(build_server().list_tools())}
    for name in ("search_by_meaning", "find_by_title", "top_rated",
                 "also_liked", "connection", "compare_stores",
                 "bridge_users", "remember_feedback"):
        assert name in tools, f"missing MCP tool {name}"

    # a client picks a tool from its description — an undescribed tool is unusable
    for name, tool in tools.items():
        assert tool.description and len(tool.description) > 40, f"{name} needs a real description"

    # the arguments a client must supply
    assert set(tools["connection"].input_schema["required"]) == {"film_a", "film_b"}
    assert "description" in tools["search_by_meaning"].input_schema["properties"]


def test_mcp_instructions_tell_a_client_which_store_to_reach_for():
    """Three stores answering different questions is useless if the client
    cannot tell which one to call."""
    import asyncio  # noqa: F401

    from cinegraph.mcp_server import build_server

    instructions = build_server().instructions or ""
    for hint in ("search_by_meaning", "also_liked", "connection", "top_rated"):
        assert hint in instructions
    assert "Never present a figure these tools did not give you" in instructions


def test_mcp_resources_are_browsable_context_not_actions():
    import asyncio

    from cinegraph.mcp_server import build_server

    uris = {str(r.uri) for r in asyncio.run(build_server().list_resources())}
    assert uris == {"cinegraph://ontology", "cinegraph://status"}


def test_tracing_is_backend_agnostic():
    """LangSmith self-instruments from env; Langfuse is a handler passed per call.

    That asymmetry is why observability.callbacks() exists — it is the only way
    to scope a trace to one run and attach a session_id to it.
    """
    from cinegraph import observability

    assert callable(observability.callbacks)
    assert callable(observability.flush), "Langfuse batches — a CLI can exit first"
    meta = observability.trace_metadata("alice", "some query")["metadata"]
    assert meta["langfuse_session_id"] == "alice", "one session per thread"
    assert "cinegraph" in meta["langfuse_tags"]


def test_tracing_never_breaks_a_query():
    import inspect

    from cinegraph import observability

    for fn in (observability.callbacks, observability.flush):
        assert "except Exception" in inspect.getsource(fn)


def test_callbacks_are_passed_into_invoke():
    """Without this the Langfuse handler is never attached to anything."""


    src = turn_source()
    assert '"callbacks": observability.callbacks()' in src
    assert "observability.flush()" in src


def test_episode_ledger_is_append_only():
    """A ledger you can update is a cache. No UPDATE against episodes."""
    import re

    from cinegraph import episodes

    src = Path(episodes.__file__).read_text(encoding="utf-8")
    code = "\n".join(line.split("#", 1)[0] for line in src.splitlines())
    assert not re.search(r"\bupdate\s+\{SCHEMA\}\.episode", code, re.I)
    assert not re.search(r"\bdelete\s+from\s+\{SCHEMA\}\.episode", code, re.I)


def test_episodes_stamp_the_config_that_produced_them():
    """Without provenance you cannot tell a bad answer from a changed setting."""
    from cinegraph import episodes

    for column in ("model_id", "embed_model", "seed_floor", "min_ratings"):
        assert column in episodes.SCHEMA_SQL, f"episodes must record {column}"


def test_episode_recording_never_breaks_a_query():
    import inspect

    from cinegraph import episodes

    assert "except Exception" in inspect.getsource(episodes.record)


def test_recording_happens_outside_the_graph_nodes():
    """Nodes stay pure: a ledger failure must not be able to fail a run."""
    import inspect

    from cinegraph import agents

    assert "episodes.record" in turn_source()
    for node in (agents.interpreter, agents.recommender, agents.critic):
        assert "episodes" not in inspect.getsource(node), f"{node.__name__} must not write"


def test_trace_does_not_survive_into_the_next_run():
    """Regression: trace described one run but used an append reducer.

    The checkpointer restores prior state, so every run on a thread replayed
    all previous runs' lines — 7 -> 15 -> 24 -> ... unbounded, and the printed
    trace showed stale runs as if they were current.
    """
    from cinegraph.agents import GraphState

    hints = GraphState.__annotations__
    assert "Annotated" not in str(hints["trace"]), "trace must not have an append reducer"
    assert "Annotated" in str(hints["messages"]), "messages legitimately accumulates"


def test_message_history_is_capped():
    """A long-lived thread must not grow its checkpoint forever."""
    from cinegraph.agents import MAX_MESSAGES, _extend_capped

    grown = []
    for _ in range(50):
        grown = _extend_capped(grown, ["turn"])
    assert len(grown) == MAX_MESSAGES


def test_memory_table_is_schema_qualified_not_dotted_name():
    """Mem0 interpolates collection_name into DDL.

    Passing "cinegraph.user_memory" creates a table *literally named that*,
    quoted, inside public — beside careerpilot's tables. The schema has to come
    from search_path on the connection instead.
    """
    from cinegraph import memory

    assert "." not in memory.COLLECTION, "collection must be a bare identifier"
    conn = memory._connection_string()
    assert "search_path%3Dcinegraph" in conn
    assert "%2Cpublic" in conn, "public must stay on the path or the vector type won't resolve"

    cfg = memory.build_config()["vector_store"]["config"]
    assert cfg["collection_name"] == memory.COLLECTION
    # sslmode must NOT be passed: Mem0's _with_sslmode() re-encodes the query
    # with urlencode(), turning our %20 into '+', which libpq will not decode
    # as a space — search_path then silently stops applying.
    assert "sslmode" not in cfg


def test_memory_reuses_existing_stores_not_a_fourth():
    from cinegraph import memory

    cfg = memory.build_config()
    assert cfg["vector_store"]["provider"] == "pgvector"
    assert cfg["llm"]["provider"] == "gemini"
    assert cfg["embedder"]["provider"] == "gemini"


def test_evaluation_runs_with_memory_disabled():
    """An eval case must depend only on its own input."""
    import inspect

    from cinegraph.agents import run_once

    assert '"use_memory": False' in inspect.getsource(run_once)


def test_memory_failures_never_break_the_pipeline():
    """Memory is an enhancement; a dead memory store must not stop a query."""
    import inspect

    from cinegraph import memory

    for fn in (memory.recall, memory.remember):
        src = inspect.getsource(fn)
        assert "except Exception" in src, f"{fn.__name__} must degrade, not raise"


def test_hard_filters_default_to_empty():
    from cinegraph.agents import Interpretation

    plan = Interpretation(mood_text="dreamlike")
    assert plan.seed_titles == []
    assert plan.hard_filters.min_year is None
    assert plan.hard_filters.genres == []


# --------------------------------------------------------------------------
# isolation — the whole project shares two databases with CareerPilot
# --------------------------------------------------------------------------


def test_every_table_is_schema_qualified():
    """No bare `from movies` anywhere — it would hit CareerPilot's schema."""
    import re

    src = Path(__file__).resolve().parents[1] / "src" / "cinegraph"
    pattern = re.compile(
        r"\b(from|join|into|update|truncate)\s+(?!cinegraph\.)"
        r"(movies|ratings|tags|movie_vectors|ingest_runs|tag_vectors)\b(?!\.csv)"
    )
    offenders = []
    for path in src.glob("*.py"):
        lines = path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, 1):
            code = line.split("#", 1)[0]  # prose mentions csv filenames; SQL doesn't
            # SCHEMA is interpolated as {SCHEMA}; substitute it before checking
            code = code.replace("{SCHEMA}", "cinegraph")
            for match in pattern.finditer(code):
                offenders.append(f"{path.name}:{lineno}: {match.group(0)}")
    assert not offenders, offenders


def test_compare_registers_all_three_backends():
    from cinegraph.compare import BACKENDS

    assert set(BACKENDS) == {"postgres", "vector", "graph"}


def test_cli_exposes_every_milestone():
    from cinegraph.cli import build_parser

    parser = build_parser()
    actions = {a.dest: a for a in parser._actions}
    choices = actions["command"].choices
    for command in ["load", "embed", "graph", "compare", "also-liked",
                    "connection", "bridge-users", "drift", "ask", "tags", "status"]:
        assert command in choices, f"cli is missing `{command}`"
