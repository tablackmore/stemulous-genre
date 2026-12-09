# Backlog triage + fix brief (cloud agents) — 2026-12-10

You work through part of the Stemulous issue backlog for Tom. Your issue list (exported from the GitHub board, because `gh` is NOT logged in here) is in `docs/backlog-input.md` on branch `cloud/backlog-input-2026-12-10` of each repo you were given (`git fetch origin cloud/backlog-input-2026-12-10 && git show FETCH_HEAD:docs/backlog-input.md`). Only take the issue numbers your prompt assigns you.

Read the repo's CLAUDE.md/README first. Tom's priorities: reliability, low latency, tight beat mixing, low-latency reliable iPhone mics, security. Code comments minimal but correct. Everything tested.

## Phase 1 — triage (report as you go)
For each assigned issue, check the CURRENT code on origin/main and decide one verdict:
- DONE: already fixed/implemented on main. Give evidence (file:line, commit, test name).
- STILL NEEDED: give a 1–3 line plan and size S/M/L.
- NEEDS TOM: needs a decision, device test, account/store/legal step, or real hardware. State the exact question.
- OBSOLETE: no longer applies (feature removed, superseded, platform dropped — e.g. Karaoke is Apple-only: Mac/iPad/iPhone; no Android/Windows for Karaoke). Say why.
- TOO BIG: L-size feature work that shouldn't be done unattended; say why.
Write each verdict to `docs/backlog-triage/<your-run-name>.md` on branch `cloud/backlog-report-<your-run-name>` and commit+push after EVERY few issues, so nothing is lost if you're cut off.

## Phase 2 — fix (parallel)
Fix every STILL NEEDED S/M issue you can. Use the Agent tool to run up to 4 fixes in parallel (each subagent gets one issue, the code context, and these rules). For each issue:
- Branch `cloud/issue-<repo-short>-<number>-<slug>` from origin/main (one issue per branch, small focused diff; never touch unrelated files).
- Tests: add/adjust tests that fail before and pass after; run the repo's real checks that work on Linux (Rust: `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` for affected crates; TS: `npx tsc --noEmit`, `npx vitest run <affected>`). Swift/Xcode does NOT exist here: for Swift changes, reason carefully, keep them small, and list exactly what the Mac must compile/run.
- Conventional Commits, trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Push early. When done, finish with an empty commit: `git commit --allow-empty -m "ready: <conventional title>" -m "<PR body: what/why/how tested; Closes #<number>>"` and push. The Mac opens the PR, gates it locally and merges.
- If a fix turns out bigger or riskier than expected, stop it, push what's useful as WIP without a ready commit, and record it in the report as TOO BIG.
- Never merge, never force-push others' branches, never delete branches, never change CI/billing/secrets/signing/entitlements/store or licence settings.
Keep the report updated with each fix's branch name and status.

## Finish
Final report section: counts per verdict, branches made, anything the Mac or Tom must do. Push it.
