# evalforge -- go-live runbook

**Goal:** turn every `_pending_` placeholder in the README into a real
benchmark number, with all artefacts (Pareto SVG, kappa table,
baselines/spider_dev.jsonl) regenerated and committed.

**Total budget:** ~$3-5 of provider spend, ~90 minutes of wall time
(of which ~30 minutes is interactive judge-calibration labelling).

**Ground rules carried forward from the project's design:**

- Every command uses `--max-cost-usd` as a hard wall. If a misconfigured
  prompt 10x's output tokens, the run aborts mid-flight rather than
  burning the full budget.
- Smoke each provider with `--limit 2` *before* the headline run. A
  bad API key or missing pricing entry should waste cents, not dollars.
- Keep `--seed 42` everywhere so the runs are bit-reproducible later.
- Every step has a clear "success signal" -- verify before moving on.

---

## Part 0 -- Preflight (5 min, $0)

### 0.1 API keys

```bash
# .env is gitignored. Copy and fill in whichever providers you have.
cp .env.example .env
$EDITOR .env
```

The full 5-model headline run wants:

- `OPENAI_API_KEY` (gpt-4o, gpt-4o-mini)
- `ANTHROPIC_API_KEY` (claude-haiku-4-5, claude-sonnet-4-6)
- `GROQ_API_KEY` (llama-3.3-70b -- free tier exists; sign up at console.groq.com)

Skip any provider you don't want to pay for. The harness silently drops
models it can't authenticate; you'll just have a smaller table.

### 0.2 Spider dataset

```bash
uv run python scripts/download_data.py spider
# Writes under $EVALFORGE_DATA_ROOT (defaults to ./data).
# If HuggingFace 401s, set HF_TOKEN in .env and re-run.
```

**Success signal:** `ls "${EVALFORGE_DATA_ROOT:-./data}/spider"` shows
`dev.json` and a `database/` directory with hundreds of `<db>/<db>.sqlite` files.

### 0.3 HumanEval source (no manual fetch needed)

`load_humaneval()` pulls `openai/openai_humaneval` from HuggingFace on
first use. To pre-warm the cache:

```bash
uv run python -c "from evalforge.data.humaneval import load_humaneval; print(len(load_humaneval()))"
# Expected: 164
```

If HF returns 401, set `HF_TOKEN` in `.env` and accept the dataset
terms once at https://huggingface.co/datasets/openai/openai_humaneval.

### 0.4 Pricing audit (catches $-hole bugs early)

```bash
cat src/evalforge/adapters/pricing.yaml
```

Confirm every model you're about to run has an entry. Missing entries
yield `cost_usd=None` and a one-time warning -- the model still runs
but the cost roll-up is wrong. Add new entries before you spend
money you can't account for.

---

## Part 1 -- Per-provider smoke test (~$0.05, 5 min)

Run each provider against 2 examples to verify keys + pricing + the cache work end-to-end.

```bash
mkdir -p results

# OpenAI smoke
uv run evalforge run \
    --config configs/experiments/baseline.yaml \
    --limit 2 \
    --max-cost-usd 0.20 \
    --results-out results/_smoke_openai.jsonl

# (Repeat for each provider you'll use, swapping the config or the model
# in the YAML. The default baseline.yaml runs gpt-4o-mini + claude-haiku.)
```

**Success signal:** the rich progress bar reaches 2/2, exit code 0, and
the JSONL has rows with `cost_usd > 0` and a sane `metric_scores`
dict. `cat results/_smoke_openai.jsonl | head -1 | jq .metric_scores`.

**If a row shows `cost_usd: null`:** add the model to `pricing.yaml`
*before* spending more.

**If everything 401s:** the `.env` isn't being picked up. Try
`uv run --env-file .env evalforge run ...` or `set -a; source .env; set +a`
before invoking.

---

## Part 2 -- Spider dev headline run (~$2.50, 15 min)

The headline 5-model table comes from a single config-driven run.

### 2.1 Author the 5-model config

Save this as `configs/experiments/spider_dev_5model.yaml`:

```yaml
# Headline run for the README's results-first table.
# Estimated cost at 100 examples x 5 models: ~$2.50 (Sonnet is the long pole).
name: spider_dev_5model
seed: 42
sample_size: 100
dataset: spider
models:
  - gpt-4o-mini                   # fastest + cheapest closed
  - gpt-4o                        # mid-tier closed
  - claude-haiku-4-5-20251001     # fastest Anthropic
  - claude-sonnet-4-6             # mid-tier Anthropic
  - groq/llama-3.3-70b-versatile  # open-weights via Groq
prompt_version: generation.v1
metrics:
  - execution_accuracy
  - exact_set_match
  - component_match
judges: []
timeout_s: 30.0
mlflow:
  enabled: true
  tracking_uri: ./mlruns
  experiment: text-to-sql
```

### 2.2 Run it

```bash
uv run evalforge run \
    --config configs/experiments/spider_dev_5model.yaml \
    --results-out results/spider_dev_5model.jsonl \
    --max-cost-usd 5.00
```

**Success signal:** progress bar hits 500/500 (100 examples x 5 models),
the running cost ticker stays under $5, exit code 0, and the JSONL has
500 rows with no missing pricing.

**If the cost guardrail trips:** the run aborts and partial results are
discarded (by design -- see Phase 10 commit notes). Inspect what the
*cache* wrote and decide whether to raise `--max-cost-usd` or drop a
model.

**If a single model errors out repeatedly:** check `mlruns/` for the
captured stderr. The orchestrator surfaces errored examples as
`metric_scores: {execution_accuracy: 0.0}` with `error_class: predicted_error`,
not as a crash -- they show up in the run.

### 2.3 Render the README assets

```bash
uv run python scripts/render_readme_assets.py \
    --results results/spider_dev_5model.jsonl
# Writes:
#   docs/assets/headline_table.md   (5-row markdown table, sorted by mean desc)
#   docs/assets/pareto.svg          (cost vs accuracy frontier)
#   docs/assets/judge_kappa.md      (placeholder until Part 4)
```

**Success signal:** `cat docs/assets/headline_table.md` shows real
model names, real means in [0, 1], real CIs labelled `wilson_score`
(n < 30) or `bootstrap` (n >= 30).

### 2.4 Promote as the regression-gate baseline

```bash
uv run evalforge update-baseline \
    --from results/spider_dev_5model.jsonl \
    --to baselines/spider_dev.jsonl
```

This is the single committed reference the gate compares future PRs
against. Update it only after a known-good run; never inside a PR
workflow (that would erase the regression signal).

---

## Part 3 -- HumanEval headline run (~$1.00, 10 min)

```bash
uv run evalforge run \
    --config configs/experiments/humaneval.yaml \
    --results-out results/humaneval_5model.jsonl \
    --max-cost-usd 2.00
```

The shipped `configs/experiments/humaneval.yaml` runs 50 examples
against claude-haiku + gpt-4o-mini. To match the SQL run's 5-model
shape, edit the `models:` list before invoking -- same cost-bound rules
apply.

**Success signal:** 50 examples x N models complete; no sandbox
timeout floods (a few are normal -- bad LLM output triggers the wall
clock). `jq '.metric_scores.pass_rate' results/humaneval_5model.jsonl | sort | uniq -c`
should show a mix of 0.0 and 1.0.

**If every example shows `pass_rate: 0.0`:** the candidate code isn't
being extracted correctly. Check `jq '.prediction' results/humaneval_5model.jsonl | head -3`
-- if it still has markdown fences, `extract_python` didn't fire (file a bug).

### 3.1 Render the second-domain assets

```bash
uv run python scripts/render_readme_assets.py \
    --results results/humaneval_5model.jsonl \
    --metric pass_rate \
    --out-dir docs/assets/humaneval
```

(Output goes to a separate dir so the SQL headline assets stay intact.
The README's HumanEval section already references this directory.)

### 3.2 Promote HumanEval baseline

```bash
uv run evalforge update-baseline \
    --from results/humaneval_5model.jsonl \
    --to baselines/humaneval.jsonl
```

---

## Part 4 -- Judge calibration (~$0.50, 35 min, mostly interactive)

### 4.1 Build a hand-labelled calibration set (~30 min interactive)

```bash
mkdir -p data/calibration
uv run python scripts/build_calibration_set.py \
    --out data/calibration/spider_50.jsonl \
    --n 50
# Walk through 50 (gold, candidate) pairs; press y/n for each.
# Half the candidates are gold-equal (likely y); half are perturbed
# (decide each on its merits).
```

**Why hand-labelled, not LLM-labelled:** the whole point of judge
calibration is to compare against ground truth. Auto-labelling defeats
the methodology.

**Success signal:** the JSONL has 50 rows with `human_label: true|false`.
`jq '.human_label' data/calibration/spider_50.jsonl | sort | uniq -c`
should show a roughly 30/20 to 25/25 split (heavily skewed labels
flatten kappa and waste the calibration).

### 4.2 Run the judge configurations

```bash
uv run python scripts/run_judge_calibration.py \
    data/calibration/spider_50.jsonl \
    --judge-spec gpt-4o-mini:zero_shot.v1 \
    --judge-spec gpt-4o-mini:rubric.v1 \
    --judge-spec claude-haiku-4-5-20251001:rubric.v1 \
    --report-out results/judge_calibration.md
```

**Success signal:** stdout shows a table of `(judge_id, kappa, n,
percent_agreement, FP, FN, abstained)`. The README's kappa table
displays whichever rows you commit.

**The honesty cutoff:** any judge with kappa < 0.4 ships as
*diagnostic*, not metric. The METHODOLOGY doc already names this
threshold; the dashboard enforces it via the `kappa_band` colouring.
If every judge under-clears 0.4, your calibration set is too small or
too uniform -- re-build with `--n 100`.

### 4.3 Update the kappa file

The render-assets script doesn't auto-pull from the calibration JSONL
(see the `judge_kappa.md` placeholder), so edit by hand from the
report output:

```bash
$EDITOR docs/assets/judge_kappa.md
# Replace the placeholder with a 3-row table:
# | Judge | Kappa | n | Band |
# |---|---:|---:|---|
# | gpt-4o-mini+rubric.v1     | 0.62 | 50 | substantial |
# | ...
```

---

## Part 5 -- Commit, push, watch CI (~5 min)

### 5.1 Stage every regenerated artefact

```bash
git status --short
# Expected:
#   M docs/assets/headline_table.md
#   M docs/assets/pareto.svg
#   M docs/assets/judge_kappa.md
#   ?? docs/assets/humaneval/
#   ?? configs/experiments/spider_dev_5model.yaml
#   M baselines/ci_smoke.jsonl  (only if you ran build_ci_fixtures.py;
#                                usually NOT updated here)
#   ?? baselines/spider_dev.jsonl
#   ?? baselines/humaneval.jsonl
#   ?? data/calibration/spider_50.jsonl   (REVIEW: in git or not?)

git add docs/assets/ configs/experiments/spider_dev_5model.yaml \
        baselines/spider_dev.jsonl baselines/humaneval.jsonl
```

**Decision: do calibration labels go in git?** They're small and they
back the README's kappa claim, so yes -- but only after you've checked
they don't contain anything sensitive. `head -3 data/calibration/spider_50.jsonl`
to eyeball.

```bash
git add data/calibration/spider_50.jsonl  # if you've reviewed it
```

### 5.2 Commit

```bash
git commit -m "docs: populate real headline numbers from go-live run

- spider_dev_5model.yaml: 5-model 100-example Spider dev config.
- baselines/spider_dev.jsonl: regression-gate reference (Part 2).
- baselines/humaneval.jsonl: HumanEval reference (Part 3).
- docs/assets/{headline_table.md, pareto.svg}: regenerated against
  the real Spider results.
- docs/assets/humaneval/: HumanEval pass-rate table + Pareto.
- docs/assets/judge_kappa.md: real kappa values from the calibration
  run (Part 4).
- data/calibration/spider_50.jsonl: hand-labelled set the kappa
  values are computed from.

Total spend: ~\$X.XX provider USD across N models."
```

### 5.3 Push and watch CI

```bash
git push
# Watch:
#   - tests.yml         -> must stay green
#   - eval-regression.yml -> smoke-gate compares baselines/ci_smoke.jsonl
#                          to itself; should be unchanged. The new
#                          baselines/spider_dev.jsonl isn't in CI's path
#                          unless you also updated the workflow to use it.
```

**Success signal:** GitHub Actions both green; the eval-regression
workflow posts (or upserts) a "No regression detected" comment on
the PR if you opened one.

---

## Part 6 -- Optional polish

These don't change the headline numbers but lift the portfolio impression.

### 6.1 Dashboard screencast (15 min)

```bash
# Terminal 1:
EVALFORGE_RESULTS_JSONL=results/spider_dev_5model.jsonl make dashboard

# Terminal 2 / screen recorder:
# - Click through Overview -> Cost/Quality -> Compare Models -> Drill Down
# - 60 seconds total; export as GIF or short MP4
# - Save to docs/assets/dashboard_demo.gif
```

Then add to README right after the Pareto SVG:

```markdown
### Dashboard

![Dashboard demo](docs/assets/dashboard_demo.gif)
```

### 6.2 Pin a "headline numbers as of YYYY-MM-DD" issue

Open a GitHub issue titled "Headline benchmark snapshot -- 2026-MM-DD"
that links the run JSONL, the commit SHA, and a one-paragraph
summary. Pin it. This gives recruiters a stable narrative anchor
even if the README evolves.

### 6.3 Tag a release

```bash
git tag -a v0.1.0 -m "First real headline numbers"
git push --tags
```

This shows up on the GitHub repo's "Releases" sidebar -- a small but
disproportionately powerful signal of "this project is being run, not
just left for dead."

---

## Failure mode quick-reference

| Symptom | Likely cause | Fix |
|---|---|---|
| Run aborts with `CostBudgetExceeded` | Output tokens 10x'd by a verbose model | Raise `--max-cost-usd` or drop the model |
| Every example shows `cost_usd: null` for a model | Missing `pricing.yaml` entry | Add it before re-running |
| Spider download 401 | HF terms not accepted | Visit dataset page, accept, set `HF_TOKEN` in `.env` |
| Every HumanEval row scores 0 | Code fences not stripped | Check `jq '.prediction' results/...jsonl` for triple-backticks |
| Sandbox timeouts on >50% of HumanEval | `timeout_s` too tight for the model | Bump to 30s in `humaneval.yaml` |
| Judge kappa < 0.4 across the board | Calibration set too small / too skewed | Rebuild with `--n 100` and balance labels |
| eval-regression CI flips to "regressed" after Part 5.3 | You updated `baselines/ci_smoke.jsonl` accidentally | `git restore baselines/ci_smoke.jsonl` and re-commit |

---

**Done.** When you've finished Parts 1-5, the README's headline table,
Pareto plot, and kappa table all carry real numbers. The blog post and
METHODOLOGY (which already reference these artefacts in the abstract)
become true claims. The project is ready to link from a portfolio.
