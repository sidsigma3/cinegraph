# The gate

Four layers, cheapest first. Each one only runs if the layer before it passed,
so a typo never costs a model call.

| Layer | Where | Blocks | Budget | Kind |
|---|---|---|---|---|
| 1 · `.pre-commit-config.yaml` | your laptop | `git commit` | < 3s | deterministic |
| 2 · `ci.yml` → `static` | GitHub runner | the **merge** | ~1 min | deterministic |
| 3 · `ci.yml` → `agent-review` | GitHub runner | the merge | ~1 min | probabilistic |
| 4 · `evals.yml` | GitHub runner | the merge / nightly alarm | ~5 min | deterministic |

Two things are worth understanding before touching any of it.

**A workflow blocks nothing by itself.** It reports pass or fail. The blocking
comes from *Settings → Branches → branch protection rule on `main` → Require
status checks to pass*. Until you add `static` to that list, a red X is only a
red X.

**A pipeline cannot un-commit a commit.** What gets gated is the *merge into
`main`*, which is why the real work happens on pull requests and why layer 1 is
deliberately tiny — a slow `pre-commit` hook is a hook people bypass.

## Deterministic vs probabilistic

Layers 1, 2 and 4 give the same answer for the same input, every time. They are
hard blockers with no override.

Layer 3 is an LLM. It is a fast, cheap reviewer that is occasionally confidently
wrong, so it is scoped differently: **the deterministic checks decide whether
the code is allowed; the agent decides whether a human should look.**

Three design choices make its output stable enough to gate on at all:

- **Three narrow lenses** (correctness, security, maintainability) instead of
  one agent asked to find everything. Narrow prompts find bugs; broad prompts
  find style nits.
- **An adversarial verifier.** Every finding goes back to a fresh call whose only
  job is to refute it. This is the step that removes false alarms, and false
  alarms are the reason most teams delete their LLM reviewer.
- **The model never produces the score.** It produces findings with a severity
  and a confidence; [`gate.py`](../scripts/gate.py) turns those into a number
  with arithmetic. That makes the score reproducible, tunable without prompt
  edits, and explainable to whoever's PR it just blocked.

```
score = 100 − Σ WEIGHTS[severity] × confidence
```

## Policy

| Condition | Result |
|---|---|
| any ruff or pytest failure | fail — always |
| a case that passed on baseline now fails | fail |
| eval pass rate drops > 5 points | fail |
| any `blocker` finding | fail |
| score < 80 | fail |
| 80 ≤ score < 90 | pass, human approval required |
| score ≥ 90 | auto-merge eligible |

## Setup, once

```bash
uv sync --dev
uv run pre-commit install                 # layer 1

gh secret set GOOGLE_API_KEY              # layer 3 — use a separate CI key
gh secret set STAGING_DATABASE_URL        # layer 4
gh secret set STAGING_NEO4J_URI
gh secret set STAGING_NEO4J_USERNAME
gh secret set STAGING_NEO4J_PASSWORD
```

Then in the GitHub UI:

1. *Settings → Branches* → protect `main`, require the `static` check.
2. *Settings → Environments* → create `production`, add yourself as a required
   reviewer. That is the manual approval step before a deploy.

## Turning the agent gate on

`agent-review` ships with `--advisory`, so it reports a score and never blocks.
Leave it that way for about two weeks and read every finding. Then tune
`WEIGHTS` and the lens prompts in [`agent_review.py`](../scripts/agent_review.py)
against what it actually reports on this codebase, drop the `--advisory` flag,
and add `agent-review` to the required checks.

Turning an untuned LLM gate on as a hard blocker on day one is the most reliable
way to get it deleted by day three.

## Using the reviewer in another repository

`agent-review.yml` is a reusable workflow, so any repo can call it as a job:

```yaml
jobs:
  agent-review:
    # `needs` must name YOUR OWN job key — whatever your lint/test job is
    # called. It is not a fixed word.
    needs: ci
    # Both halves matter. On a `push` event `github.event.pull_request` is
    # null, and GitHub coerces null and false alike to 0 — so the fork check
    # alone evaluates true on a push to main.
    if: >-
      github.event_name == 'pull_request' &&
      github.event.pull_request.head.repo.fork == false
    uses: sidsigma3/cinegraph/.github/workflows/agent-review.yml@v0.1.1
    with:
      paths: "*.js *.ts *.tsx"     # space separated, no quotes
      min-score: 80
      rpm: 5                       # required on the Google AI free tier
      reviewer-ref: v0.1.1         # keep in step with the @ref above
    secrets:
      GOOGLE_API_KEY: ${{ secrets.GOOGLE_API_KEY }}
```

**On the free tier, set `rpm: 5`.** Google allows 5 requests per minute there,
and three lenses firing in parallel exceed that before the review starts. The
symptom is a `429`, after which Gemini answers as plain text rather than a tool
call — which looks like a parsing bug and is really a quota one.

| Input | Default | Notes |
|---|---|---|
| `paths` | `*.py *.yml *.yaml *.toml` | **change this.** The default reviews nothing in a JS repo |
| `min-score` | `80` | fail below. Higher is better — 100 is clean |
| `review-score` | `90` | between the two, warn that a human should look |
| `advisory` | `false` | report but never fail. Opt in while tuning |
| `allow-partial` | `false` | pass even when a lens died. See below |
| `rpm` | `0` | cap requests/minute. **Set to 5 on the free tier** |
| `concurrency` | `3` | parallel model calls |
| `model` | `gemini-3.6-flash` | Gemini only today |
| `reviewer-ref` | `main` | which version of the scripts to run |

**Incomplete coverage fails by default.** A review that did not happen produces
zero findings, zero penalty, and therefore a perfect 100 — the score is
structurally incapable of expressing "nobody looked". So coverage is gated
separately: if a lens died or the diff was truncated, the job fails and the
verdict is `partial`, never `pass`. `allow-partial: true` restores the lenient
behaviour; `advisory: true` is the better soft landing while tuning.

Outputs `score` and `verdict` (`pass` / `fail` / `not-reviewed`), so a caller can
branch on the result.

Things a caller needs to know:

- **Bring your own key.** Nothing is shared but the code. Fork pull requests get
  no secrets, so guard the job with
  `github.event.pull_request.head.repo.fork == false`.
- **Pull requests only.** The job diffs against the base branch, which a push to
  main does not have.
- **Put it after lint and tests**, gated with `needs:`. Reviewing code whose
  tests already fail spends tokens to tell you something you know.
- **Budget 20–60 s**, network-bound on three lens calls plus one per finding.
- It reviews *changed source code*. It is not a dependency scanner — for CVEs in
  packages use `npm audit` or Dependabot, which are free and deterministic.

The mechanic worth understanding: when another repo calls this, `actions/checkout`
checks out *their* code, not CineGraph's. The workflow file travels but the
scripts beside it do not, so the workflow does a second, sparse checkout of
`sidsigma3/cinegraph` into `.agent-review/` to fetch them.

## Releasing

`deploy.yml` fires on a `v*` tag, never on a merge. Two jobs: `verify` re-runs
the whole deterministic gate against the tagged commit, then `release` builds a
GitHub Release with the wheel and sdist attached.

```bash
git checkout main && git pull          # tag what is actually on main
# bump `version` in pyproject.toml if needed, commit it
git tag v0.1.0
git push origin v0.1.0
```

`verify` re-tests on purpose. CI already ran on the pull request, but a tag can
point at any commit — never assume the thing you are shipping is the thing you
tested. It also runs `scripts/check_version.py`, which fails the release if the
tag and `pyproject.toml` disagree; a wheel named `cinegraph-0.1.0` attached to a
release called `v0.2.0` is the kind of mistake nobody notices until a bug report
arrives against a version that was never built.

The pause before `release` is `environment: production`. It does nothing until
you create that environment and add yourself under *Settings → Environments →
production → Required reviewers*. Environment secrets live there too, and are
strictly better than repository secrets for deploys: a secret scoped to
`production` cannot be read by `static` or `agent-review`.

To roll back, tag the previous commit again under a new version, or point people
at the older release. Note that code rollback is easy and **data rollback is
not** — see the derived-store warning below.

### The derived stores are the risky part

Shipping the code is the easy half. `movie_vectors` and the Neo4j graph are
*projections* of Postgres, and a release can invalidate them without failing a
single test: change `EMBED_MODEL` and every stored vector came from a different
model; change the ontology and the graph no longer matches the code querying it.

So a real deployment here is not just the wheel:

```
1. ship the code
2. cinegraph drift show                       is the derived state still valid?
3. cinegraph embed --rebuild / graph rebuild  if not — must be idempotent
4. cinegraph eval local --json                did quality survive the rebuild?
5. smoke test
```

Step 3 has to tolerate running twice, because retries happen. And once you have
rebuilt embeddings with a new model the old vectors are gone unless you kept
them — which is why step 4 exists before you rebuild the second store.

## The eval baseline

`evals-baseline.json` is the contract for layer 4. It does not exist yet —
the first run of `evals.yml` writes it and passes. After that, a drop in pass
rate fails the job.

When you *deliberately* change quality expectations (adding harder cases,
changing the model), accept a new baseline in its own commit:

```bash
uv run cinegraph eval local --json evals.json
cp evals.json evals-baseline.json
git commit evals-baseline.json -m "eval: accept new baseline"
```

`evals.yml` is not part of the per-PR path, because `cinegraph eval local`
needs a loaded Postgres, a populated Neo4j and real model calls. It runs
nightly, on demand, and on any PR carrying the `run-evals` label — use that
label on changes to `agents.py`, `resolve.py`, or the prompts.

## Costs and gotchas

- Only the **diff** is sent to the model, capped at 60k chars, and truncation is
  reported. A gate that silently reviewed 10% of a change and said PASS is worse
  than no gate.
- `agent-review` skips PRs from forks: forked PRs do not receive repository
  secrets, so the job would fail on a missing key.
- A crashing lens fails the job rather than returning an empty list. Otherwise
  "the reviewer died" would be indistinguishable from "the reviewer found
  nothing".
- Prompt injection is assumed: the diff is data, findings are structured (the
  model has no way to emit "approved"), and the deterministic layers run
  independently of anything the model says.
- Ruff is pinned exactly and its rule set is declared in `pyproject.toml`. With
  a floating version, a new ruff release turns CI red on a day nobody touched
  the code.
- The same trap applies to model ids: Google retires them, and `gemini-2.0-flash`
  already 404s. `REVIEW_MODEL` is set in the workflow so the fix is one line in
  one place.
- `temperature=0` is requested but the gemini-3.x flash models use fixed
  sampling and ignore it. Run-to-run stability comes from the verifier pass and
  from the score being arithmetic, not from the model being deterministic.
