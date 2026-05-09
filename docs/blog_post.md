# Building an LLM Eval Harness That Doesn't Lie to You

Most public LLM eval projects you'll find on GitHub today look something like this: a Jupyter notebook, a 200-line file with `langchain` in the imports, a single accuracy number printed at the bottom, and maybe a bar chart. They are useful as demos. They are not useful as evidence.

I built `evalforge` because I wanted to know what an *honest* eval pipeline looks like — one I'd trust if I were on call for a model rollout, not one I'd build for a tutorial. The flagship benchmark is text-to-SQL on Spider and BIRD, but the components are designed so a second domain plugs in without rewriting the harness. Three months in, the codebase is around 12k lines, ships with 515 fast unit tests, and produces every number with a confidence interval and a method label. This post is a candid tour of what surprised me along the way and what's still broken.

## The shape: three stacked methodologies, not one

The first design decision was that *one accuracy number is a lie of precision*. Even on a clean academic benchmark like Spider, "execution accuracy" — does the predicted SQL return the same result set as the gold SQL? — captures real signal but misses real failures. Two queries can return the same rows with different column names, or the same rows in a different order when the gold query has a top-level `ORDER BY`. So the harness ships three programmatic metrics:

1. **Execution Accuracy (EA)** — the headline binary number. Did the predicted SQL execute, did it return rows, and do those rows match the gold rows under a documented equivalence relation (multiset comparison with column-name positional matching, top-level `ORDER BY` detection, NULL/bool/numeric-tolerance/string-case cell rules)?
2. **Exact Set Match (ESM)** — Spider's original syntactic metric, with paren-aware projection sorting, comment/alias canonicalization, and whitespace normalization. Useful as a tighter check when EA's tolerances feel too generous.
3. **Component Match** — per-clause F1 over `SELECT` / `WHERE` / `GROUP BY` / `HAVING` / `ORDER BY`. Diagnostic, not summary: this is the metric that tells you *which* clause your model is getting wrong, even when EA passes.

On top of these sit a calibrated LLM-as-judge layer (more on calibration below) and a small adversarial set probing specific failure modes. The combined report ships every metric together. If a model passes EA but fails Component Match on `WHERE`, that's an actionable signal — and you only see it because the metrics are reported side by side.

## The surprise: bootstrap CIs aren't enough

Most "honest" eval projects stop at "we report 95% confidence intervals." For a single model on a single metric, fine. But the moment you compare two models on the same example set — which is the entire point of an eval — *unpaired* tests on paired data are a methodological mistake. The variance in the per-example difficulty floods the variance in the per-model effect, and you'll either over-claim significance or under-claim it.

So `evalforge` ships paired tests by construction: McNemar's exact-binomial test for binary metrics like EA, paired bootstrap for continuous metrics like Component F1. The API enforces this by refusing to compare without aligned example IDs. You can't accidentally call the wrong test.

The other detail I'm proud of is that every CI is *method-labelled*. When n < 30 on a binary proportion, `bootstrap_ci` is wrong (the asymptotic assumptions don't hold), so the harness uses `wilson_ci` and reports `method: "wilson_score"` in the row. For larger n or continuous metrics, percentile bootstrap and `method: "bootstrap"`. A reader looking at the report can tell at a glance which estimator produced which interval. This level of method-labelling is rare in academic SQL evals and unheard of in vendor demos.

## The fight I didn't expect: calibrating the judge

I'd assumed the LLM-as-judge layer would be the easy part. Spin up a strong model, give it a rubric, ask "is this SQL correct?", aggregate. Done. What I learned writing this is that judges *lie* — not maliciously, but they pattern-match the way they were trained to. A judge that always says "yes, looks correct" gets EA-correlation around 0.6 on a benchmark where 60% of predictions are correct. That's a coin flip dressed in a rubric.

The hard part is calibrating *before* deployment. `evalforge` has a calibration harness that takes a labelled set (built via `scripts/build_calibration_set.py` using gold-perturbations as the cold start) and reports Cohen's kappa vs human gold for every judge configuration. Below kappa = 0.4 (Landis-Koch's "moderate" boundary) the judge ships as a *diagnostic*, not a metric — its verdicts inform error analysis but don't roll up into headline numbers. The dashboard's Judge Calibration page surfaces this banding (slight / fair / moderate / substantial / almost perfect) directly, so a reader can see exactly how much to trust each judge.

The second judge insight: abstention is a feature. A judge that's allowed to return `correct: None` on cases it's unsure about is more useful than one that guesses. The kappa we report excludes abstained cases, and the abstention rate ships in the same row — high abstention is a signal that the judge needs a better prompt or a better model, not that its kappa is unreliable.

## The fight I really didn't expect: the regression gate's small-n honesty wall

The Phase 10 work was a CI workflow that compares a candidate eval against a committed baseline JSONL on every PR, fails the merge if any model regresses past a threshold, and posts an idempotent comment with per-model deltas. The shape was easy. The fixture sizing was not.

I built the demo fixture with n=5 — 5 examples per model, mock-A regressing from 5/5 correct to 1/5. Visually obvious; statistically inconclusive. McNemar's exact-binomial test on 4-vs-0 discordance at n=5 yields p = 0.125. At alpha = 0.05, the gate said "unchanged" — *because the gate is statistically honest*. The regression was real, but the test had no power.

I had two options: lower alpha to make the demo trip (dishonest), or scale up the fixture (boring). I scaled up to n = 20, where the same regression yields p ≈ 6e-5 and the gate exits 1 cleanly. The fixture-size doc comment now explains the math in three lines, so the next person who touches it understands *why* the demo isn't smaller. The lesson generalizes: when your test is honest, your demos have to be honest about their power.

## The detail that mattered more than I expected: cost guardrail mid-run

`evalforge` runs against real provider APIs. Real APIs have failure modes — a misconfigured prompt that produces 10x output tokens, a retry loop that doesn't back off, a 1000-example run that costs $50 instead of $5. Most eval harnesses catch this *after the fact* by tallying spend at the end of the run. That's too late.

So `evalforge run` accepts `--max-cost-usd N` and the orchestrator's progress callback raises `CostBudgetExceeded` mid-run when cumulative spend crosses N. The crucial implementation detail: the guardrail composes *before* the progress bar update, so the user never sees the bar flash a misleading "$X.XX" with a number above the limit. It's a UX detail that emerges from short-circuit composition, and it took me an embarrassingly long afternoon to get the order right.

## What's still wrong

A portfolio post that doesn't tell you what's broken is marketing. Here's what is.

- **The README's headline numbers are placeholders.** I haven't run the full 5-model Spider benchmark on real provider keys yet — the rendering pipeline is production-ready (a script regenerates the table, the Pareto SVG, and the kappa table from any results JSONL), but the numbers above the fold today are `_pending_`. That's deliberately honest, and deliberately unfinished.
- **The adversarial set is tiny.** Five hand-curated examples covering schema perturbation, implicit join, negation, null semantics, ambiguous quantifier. Pass-rate numbers on this set carry wide CIs. Treat it as qualitative until I expand the seed corpus.
- **One domain only.** Text-to-SQL is the flagship; the eval primitives (loader / adapter / metric / judge / runner / reporter) are designed to extend, but until I plug in a second domain (RAG retrieval, code-gen, tool-use are the candidates) the abstractions have only been validated against one shape.
- **No screencast yet.** The dashboard works against real or synthetic data, but I've held off recording until there are real numbers behind it. A demo of mock-A and mock-B looks like a toy.

## What this is, in one sentence

`evalforge` is the eval harness I'd want on call for a model rollout: every number has a CI, every CI has a method label, every comparison is paired, every judge is calibrated, and every PR runs the regression gate before the merge button is clickable.

If that resonates — if you've felt the gap between "demo eval" and "production eval" and want a project that takes that gap seriously — the code is at [github.com/rishabhpatil/evalforge](https://github.com/rishabhpatil/evalforge). Issues and PRs welcome.
