---
status: open
priority: P1
created: 2026-12-05
updated: 2026-12-05
tags: mlx, pocket-tts, upstream-sync, pull-requests
type: feature
issue_kind: track
context: Plan 003 approved 5 Dec 2026. Target upstream a228e82, small models in scope, PRs per the plan table. S1 and S2 are built; V0 and S0 wait on downloads.
---

# Issue 003: Sync with upstream Pocket TTS v4 and settle the open PRs

## Problem

`0.3.0` was ported from upstream `kyutai-labs/pocket-tts@41cbc84` (package 3.3.0). Upstream `main` is now 55 commits ahead at `a228e82` (3 Dec 2026). It has shipped v4.0.0 and v4.0.1:

- a new default English model (`english_2026-10`) and `english_2026-10_wer_rl`;
- six small English models (18m, 7m, 2m, plus `refl` variants), which need new architecture options;
- chunker fixes for decimals, URLs, titles and closing quotes;
- an opt-in continuation mode, `teacher_force_previous_chunk`;
- several small correctness fixes.

Loading a v4 YAML in the port fails, because the config schema forbids unknown fields.

Seven external PRs (#4 to #10, all by `2b3pro`) are open. GitHub marks all seven `CONFLICTING`, and none applies to `main`. Six of them were written against the v0.2.1 code before the 0.3.0 rewrite. Issue #3 (a voice-cloning crash in 0.2.1) is also open.

## Context

- Plan: `koder/plans/003_sync_upstream_v4_and_open_prs/INDEX.md`
- Previous sync: issue 001 and plan 001, against `41cbc84`.
- Upstream estelle report: kyutai-labs/pocket-tts#372, still open. One comment, our own.

## Proposed Direction

Follow plan 003. First verify issue #3 on 0.3.0. Then sync upstream in slices, each gated by a parity check. Then reimplement the PR work that still has value on the synced code, credit the author, and close the superseded PRs. Comment on or close a PR or issue only when the owner says so.
