# prompts-readme.md

How to use `Prompts.md` and `CLAUDE.md` to build the `evalforge` project end-to-end with Claude Code. Read this **before** opening Claude Code.

---

## What these three files do

| File | Purpose | Who reads it |
|---|---|---|
| `CLAUDE.md` | Persistent project context: goals, stack, conventions, hard rules. | Claude Code, every session. |
| `Prompts.md` | 12 sequential build prompts, one per phase. | You — copy/paste one phase at a time. |
| `prompts-readme.md` | This file. Setup, workflow, troubleshooting. | You — once, before starting. |

You will not paste `CLAUDE.md` or `prompts-readme.md` into Claude. You will paste *prompts from `Prompts.md`*, one phase at a time, into a Claude Code session that already has `CLAUDE.md` checked into the repo.

---

## Prerequisites

1. **Claude Code installed.** Get it from Anthropic's docs (`https://docs.claude.com`). Use the latest version.
2. **Superpowers plugin installed.** This is the open-source skills framework by Jesse Vincent (obra) at `https://github.com/obra/superpowers`. It gives Claude Code the brainstorming, planning, TDD, debugging, and verification workflows the prompts assume.
3. **Python 3.11+** and **`uv`** (`https://docs.astral.sh/uv/`).
4. **Git**, **`gh` CLI** (for the CI phase).
5. **API keys** for at least Anthropic and OpenAI. Optionally Groq (for fast Llama). Put them in `.env` (the bootstrap phase creates `.env.example`).
6. **Disk space**: ~5 GB for Spider + BIRD datasets and MLflow runs.

---

## Installing Superpowers

Inside Claude Code, run:

```
/plugin install superpowers@claude-plugins-official
```

(This is the official Anthropic plugin marketplace path.) Then quit and restart Claude Code. At session start you should see a hook injection mentioning Superpowers — that's the signal it's active.

If you prefer the community marketplace:

```
/plugin marketplace add obra/superpowers-marketplace
/plugin install superpowers@superpowers-marketplace
```

Verify with `/help` — you should see commands like `/superpowers:brainstorm`, `/superpowers:write-plan`, `/superpowers:execute-plan`.

The skills the prompts assume are available:
- `brainstorming` — design refinement before code.
- `writing-plans` — task breakdown.
- `subagent-driven-development` / `executing-plans` — disciplined execution.
- `test-driven-development` — RED → GREEN → REFACTOR.
- `systematic-debugging` — four-phase root cause when something breaks.
- `verification-before-completion` — don't claim done without proof.
- `using-git-worktrees` — one branch per phase.

You don't need to invoke them by name — they activate automatically when relevant. The prompts in `Prompts.md` mention them so you know what to expect.

---

## Other open-source skills worth installing

These complement Superpowers nicely; install whichever matches your workflow:

- **`obra/superpowers-lab`** — experimental skills (`https://github.com/obra/superpowers-lab`).
- The skill files already shipped with Claude Code (`/mnt/skills/public/`) cover document creation (docx, pptx, pdf, xlsx) and frontend design. The blog-post deliverable in Phase 11 may benefit from them.

All of these are open source.

---

## One-time setup

```bash
# 1. Make a fresh directory
mkdir evalforge && cd evalforge

# 2. Place CLAUDE.md, Prompts.md, and prompts-readme.md in the root.
#    (CLAUDE.md is the only one Claude Code reads automatically.)

# 3. Initialize git (the bootstrap phase will commit, but the repo needs to exist)
git init

# 4. Open Claude Code in this directory
claude
```

When Claude Code starts, it will read `CLAUDE.md` automatically. Confirm this by asking: "What's the project goal and tech stack?" — if the answer is grounded in CLAUDE.md, you're good.

---

## The build workflow

**One phase per session.** Sessions are not free of cost or context — keeping them focused is the discipline.

For each phase, in order:

1. **Open `Prompts.md` and copy the prompt for the next phase.**
2. **Start a new Claude Code session in the project directory.** This is important — fresh context per phase prevents drift.
3. **Paste the prompt.** Claude will (usually) start by invoking `brainstorming` if the phase calls for it.
4. **Engage with the brainstorm honestly.** This is where you push back on assumptions, raise edge cases, and shape the design. Don't rubber-stamp it.
5. **Approve the plan.** The `writing-plans` skill produces a task list. Read it. If a task seems wrong, say so before execution begins.
6. **Let it execute.** With `subagent-driven-development`, Claude will dispatch tasks to subagents, run tests, and report back. Watch but don't micromanage.
7. **Run the verification step manually too.** Trust but verify. The phase's "Acceptance" section in `Prompts.md` is your checklist.
8. **Commit.** Conventional Commits format. The git log is part of the portfolio.
9. **Update CHANGELOG.md.** One line per phase.
10. **Close the session.** Open a fresh one for the next phase.

---

## When something fails

Things will fail. That's expected. The recovery protocol:

**If a test fails during execution:**
- Don't ask Claude to "just make it pass". That's how bad code gets shipped.
- Invoke `systematic-debugging` explicitly: "Use systematic-debugging to find the root cause."
- Once the root cause is identified, decide: fix the code, or fix the test? Both are valid. Document the choice.

**If Claude generates plausible-but-wrong code:**
- Stop the execution.
- Ask Claude to explain the failing assumption in plain English.
- This usually surfaces a missing piece of context. Add it to `CLAUDE.md` so future sessions don't repeat the mistake.

**If a phase's verification step fails:**
- Don't move on. Bad foundations compound.
- Open a new session, re-read `CLAUDE.md`, paste the failing test output, ask for a fix.

**If you find a real bug in the design** (not an implementation issue):
- Update `CLAUDE.md` and `METHODOLOGY.md`.
- Add a `decisions/` directory with an ADR (architecture decision record) explaining what changed and why.
- This is signal, not noise. Recruiters read decision records.

---

## Keeping context clean

Long Claude Code sessions accumulate context that can confuse later turns. Mitigations:

- **One phase per session.** Already covered.
- **Use `using-git-worktrees`** so each phase is on its own branch — the repo state itself acts as context.
- **Don't paste large files into prompts** unless asked. Reference paths instead; Claude can read them.
- **If a session is going off the rails**, end it and start fresh. The next session will read `CLAUDE.md` and pick up from the committed state.

---

## How long this takes

Rough estimates with reasonable focus and decent API throughput:

| Phase | Time |
|---|---|
| 0 — Bootstrap | 30–60 min |
| 1 — SQL Sandbox | 1–2 hours |
| 2 — Dataset Loading | 1–2 hours |
| 3 — Model Adapter | 2–3 hours |
| 4 — Programmatic Metrics | 2–3 hours |
| 5 — LLM-as-Judge + Calibration | 4–6 hours (includes manual labeling) |
| 6 — Adversarial Tests | 3–4 hours (mostly review) |
| 7 — Eval Orchestration | 3–4 hours |
| 8 — Statistical Analysis | 2–3 hours |
| 9 — Streamlit Dashboard | 4–6 hours |
| 10 — CI/CD Regression | 3–4 hours |
| 11 — Documentation | 4–6 hours |
| 12 — Second Domain (optional) | 6–10 hours |

Total: ~35–55 hours over 2–4 weeks at a sustainable pace. The optional Phase 12 adds another week but is the strongest single signal of seniority.

---

## Cost expectations

Most of the cost is in Phase 5 (calibration, multiple judge configs) and Phase 7 (running real evals). Rough estimates:

- Per full Spider dev eval (1k examples, 5 models, no judge): **~$5–15** depending on model mix.
- Per judge calibration run (50 examples × 3 prompts × 2 judges): **~$1–3**.
- CI regression runs (50 examples × 2 cheap models): **~$0.10–0.30** per PR.
- Total over the project lifetime: **$50–150** is a realistic budget if you cache aggressively. Caching is built in from Phase 3 — use it.

---

## What "done" looks like

You're done when a hiring manager opening the GitHub repo for 90 seconds:

1. Sees a results table with confidence intervals in the README.
2. Sees a Pareto SVG and a judge calibration kappa table.
3. Can click into the dashboard screenshots and understand them.
4. Can read the methodology doc and tell that you understand statistics.
5. Can see CI failing on a deliberately-bad prompt and understand why that's the point.
6. Has read the blog post and felt that the author is honest about what was hard.

If any of those is missing, you're not done.

---

## What this signals to recruiters

Building this project well demonstrates, in order of how impressive each is:

1. **You can build evaluation infrastructure** — the rare skill that LLMOps teams desperately need.
2. **You take statistics seriously** — confidence intervals, agreement metrics, paired tests. Most candidates don't.
3. **You can integrate eval into CI/CD** — moving from "I ran an eval once" to "evals run on every change" is a step-change in seniority.
4. **You write maintainable code** — tests, type hints, clean separation of concerns.
5. **You communicate** — README, methodology doc, blog post.

The combination is rare. Be honest in the write-ups about what's hard and what you'd do differently — false confidence reads worse than acknowledged limits.

---

## Final note

This is a real project, not a demo. Treat it like one. The code, the docs, and the git history are all part of the portfolio. Skipping verification, skipping tests, skipping the brainstorm — all of it shows up in the final artifact and weakens the signal.

Good luck. Build it well.
