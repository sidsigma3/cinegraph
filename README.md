# CineGraph

One dataset stored three ways, then three agents that each retrieve from a
different store — because each answers a question the others physically can't.

| store | what it holds | the question only it can answer |
|---|---|---|
| **Postgres** | the facts | *"top-rated sci-fi with 100+ ratings"* — exact filters, joins, aggregates |
| **pgvector** | the meaning | *"dreamlike film about memory"* — finds films whose text contains none of those words |
| **Neo4j** | the connections | *"how is Toy Story connected to Blade Runner?"* — variable-depth traversal |

Postgres is the **source of truth**. The other two are projections rebuilt from
it — that is the entire architectural claim, and milestone 5 exists to prove
what happens when you forget it.

```
CSV ──> Postgres ──rebuildable──> pgvector
              └────rebuildable──> Neo4j

"like Inception but well-rated"
   └─> agent 1 interpreter ── pgvector ─> seeds
        └─> agent 2 recommender ── Neo4j ─> candidates
             └─> agent 3 critic ── Postgres ─> ranked picks + why
```

---

## Setup

**1 · Get the data** (1 MB, no signup)

```bash
curl -O https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip ml-latest-small.zip
```

**2 · Credentials** — copy `.env.example` to `.env` and fill it in. All of it is
reused from CareerPilot; nothing new to sign up for.

```bash
cp .env.example .env
```

**3 · Install**

```bash
uv sync
```

Then either `uv run cinegraph <command>` or `uv run python -m cinegraph.<module>`.

### Isolation — you are sharing both databases

- **Postgres.** Everything lives in a dedicated `cinegraph` schema. `movies` is
  exactly the kind of table name two projects collide on.
- **Neo4j.** AuraDB Free gives you *one* database, so labels share a namespace.
  CareerPilot already owns `:Run`, so CineGraph tracks ingests as **`:CineRun`**.
  Its other labels (`:Movie`, `:User`, `:Genre`, `:Tag`) don't clash.
- `graph rebuild` only ever deletes nodes carrying a CineGraph-owned label.
  A node without one is never touched.

---

## The seven milestones

### M1 · Postgres + the compare CLI

```bash
uv run cinegraph load
uv run cinegraph status
uv run cinegraph compare "matrix" --only postgres
```

**Verify:** `movies` ≈ 9,742 · `ratings` ≈ 100,836 · `tags` ≈ 3,683 ·
`compare "matrix"` returns The Matrix and its sequels ·
`compare "dreamlike"` returns **nothing** — that's the point.

> Exact search is fast, precise, and completely blind to meaning. This is the
> baseline the other two stores have to beat.

### M2 · pgvector — same database, new question

```bash
uv run cinegraph embed
uv run cinegraph compare "dreamlike film about memory"
```

**Verify:** pgvector now returns Memento / Eternal Sunshine · the Postgres
section still returns nothing for the same query ·
`select count(*) from cinegraph.movie_vectors` matches your movie count.

> What you put *inside* the embedded text is the entire quality of retrieval.
> Try it: edit `build_content()` in [embed.py](src/cinegraph/embed.py#L101) to
> drop the tags, then `cinegraph embed --rebuild`, and watch mood queries get
> noticeably worse. Ten minutes well spent.

### M3 · Neo4j — edges, not strings

```bash
uv run cinegraph graph build
uv run cinegraph also-liked "Toy Story"
uv run cinegraph connection "Toy Story" "Blade Runner"
uv run cinegraph bridge-users
```

**Verify:** `connection` returns a path — note its length wasn't knowable in
advance · CareerPilot still works (`uv run python -m careerpilot.kg stats`
unchanged) · run `graph rebuild` twice — counts identical, no duplicates.

> Genres as a *string* can only be filtered; genres as *edges* can be traversed.
> And `shortestPath` over variable depth is the query no amount of SQL or
> embedding similarity replaces.

### M4 · The three-way comparison

```bash
uv run cinegraph compare "Inception" --explain
uv run cinegraph compare "lonely robot in a wasteland"
uv run cinegraph compare "movies for a rainy Sunday"
```

`--explain` prints the actual SQL / SQL+vector / Cypher that ran, so the three
query shapes can be read together.

> Three different answers, none of them wrong. They answer three different
> questions that sound identical in English.

### M5 · Break it on purpose — do not skip

```bash
uv run cinegraph drift break    # change the source of truth, and only that
uv run cinegraph drift show     # postgres: new title. pgvector + neo4j: old title.
uv run cinegraph drift heal     # rebuild both projections
uv run cinegraph drift show     # they agree again
uv run cinegraph drift revert
```

Nothing errors. No warning is printed. The three stores just quietly disagree.

> Derived stores drift silently. This is exactly the bug living in CareerPilot
> right now (`jobs.json` has 31 rows, `job_chunks` has 27). If a store can't be
> regenerated from the source of truth, it **is** a source of truth, and you now
> own a consistency problem forever.

*(The build plan's snippet uses `movie_id = 27205` — that's Inception's id in
the full MovieLens/TMDB. In `ml-latest-small` it's `79132`, so
[drift.py](src/cinegraph/drift.py) resolves the id by title instead.)*

### M6 · Three agents in one LangGraph

```bash
uv run cinegraph ask "like Inception but funnier" --thread demo
uv run cinegraph ask "and nothing before 2000" --thread demo   # remembers
uv run cinegraph ask "asdfgh qwerty"                            # trips the conditional edge
```

```
START ─> interpreter ─┬─> recommender ─> critic ─> END
                      └─ no seeds ────> give_up ─> END
```

| agent | store | LLM? |
|---|---|---|
| 1 · interpreter | pgvector | yes — turns loose language into `{mood_text, seed_titles, hard_filters}` |
| 2 · recommender | Neo4j | **no** — 2-hop traversal is deterministic |
| 3 · critic | Postgres | yes — writes 5 picks citing the real aggregates |

**Verify:** run twice with the same `--thread` and the second run remembers the
first · the trace shows pgvector → Neo4j → Postgres in that order · a nonsense
query trips the conditional edge instead of returning garbage.

> Agents choose *stores*; they don't invent queries. Notice how much of a
> "multi-agent AI system" turns out to be ordinary database work with a model at
> the edges.

### M7 · Stretch — where vector and graph collaborate

```bash
uv run cinegraph tags all              # embed -> cluster -> report -> push
uv run cinegraph tags similar "Memento"
```

`sci-fi`, `scifi` and `science fiction` are three separate strings in
`tags.csv`. pgvector decides which mean the same thing (cosine ≥ 0.92,
frequency-ordered greedy clustering); Neo4j records the decision as
`(:Tag)-[:ALIAS_OF]->(:Tag)`; Cypher then traverses `[:ALIAS_OF*0..1]` so
variants still match.

> Entity resolution is the genuinely hard part of graph building — harder than
> schema design. It's also the only place your vector store and graph store
> *work together* rather than sitting side by side.

---

## The three query shapes

```sql
-- postgres: facts
select m.title, avg(r.stars) avg, count(*) n
from cinegraph.movies m join cinegraph.ratings r using (movie_id)
where m.genres ilike '%Sci-Fi%'
group by m.title having count(*) > 100
order by avg desc limit 10;
```

```sql
-- pgvector: meaning
select m.title, 1 - (v.embedding <=> %s::vector) as sim
from cinegraph.movie_vectors v join cinegraph.movies m using (movie_id)
order by v.embedding <=> %s::vector limit 10;
```

```cypher
// neo4j: connections
match p = shortestPath(
  (a:Movie {title:'Toy Story'})-[:RATED*..6]-(b:Movie {title:'Blade Runner'}))
return [n in nodes(p) | coalesce(n.title, n.user_id)]
```

**Two databases, three shapes.** pgvector isn't a separate database — it's a
column type inside Postgres. Which is why shapes 1 and 2 combine in a *single*
statement: *"films that feel like this, made after 2000, that 100+ people
rated"*. A standalone vector service needs two round trips and manual
reconciliation.

---

## Five things that will bite

| symptom | cause & fix |
|---|---|
| Embedding fails with a dimension error | `gemini-embedding-001` returns **3072** dims; pgvector's HNSW caps at 2000. Pass `output_dimensionality=768` — `EMBED_DIMS` in `.env`. |
| Vectors have norm ≈ 0.59 | Gemini doesn't re-normalise after truncation. Cosine ranking still works, but `normalise()` keeps the numbers interpretable. |
| Neo4j import takes forever | 100k `RATED` edges one statement at a time is thousands of round trips. `UNWIND` batches of ~1000 — see `RATED_BATCH`. |
| CareerPilot's graph queries break | Label collision — Aura Free is one database. Use `:CineRun`, never `:Run`. |
| Checkpointer errors on connect | Needs `row_factory=dict_row`, `autocommit=True`, `prepare_threshold=0`, and the Supabase **session** pooler (5432), not the transaction pooler (6543). See `db.checkpointer_conn()`. |

---

## Layout

```
src/cinegraph/
  config.py    .env -> typed settings, override=True
  db.py        connections, DDL, ingest_runs        M1
  load.py      CSVs -> Postgres (source of truth)   M1
  embed.py     Postgres -> pgvector projection      M2
  graph.py     Postgres -> Neo4j projection         M3
  compare.py   one query, three stores, --explain   M1/M2/M4
  drift.py     break / show / heal the projections  M5
  agents.py    the three-agent LangGraph            M6
  resolve.py   tag entity resolution                M7
  cli.py       one entry point for all of it
```

Run `uv run pytest` for the offline tests (parsing, content-building,
normalisation, graph wiring — no credentials needed).

---

MovieLens `ml-latest-small` (CC) · LangGraph · Supabase Postgres + pgvector ·
Neo4j Aura · `gemini-embedding-001@768`
