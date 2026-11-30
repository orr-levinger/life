# Memory on the Live page: plan

**Goal:** two Brain tiles on the Live page: Memory (the notebook's cells) and Notebook in use (how much the living write
in it).

**Architecture:** `world_now` (src/evolve.py) adds `memory: {cells, in_use}` from the world's rule `memory_cells` and
each living learner's notebook (`learner.notebook(slot)`); the page's Brain group gets two tiles filled from it.

**Tech Stack:** Python 3.12 (unittest), the page's plain JavaScript.

**Spec:** `docs/superpowers/specs/2026-11-30-memory-tiles-design.md`.

## Global Constraints

- Nothing in the world changes: `world_now` only reads (the recorded world's test stays OK).
- Tests small (a hand-made world, a few steps); one commit for the task.

## Review Focus

`in_use` is None (not 0) without memory; the tiles live in the Brain group with the others.

### Task 1: The two tiles

**Files:** `src/evolve.py`, `src/viewer.html`. Tests: `tests/test_memory.py` (two tests added).

- [x] Step 1: tests first: a world with memory (a learner of 32 cells, 4 creatures, each acts 3 steps): `world_now`'s
  `memory` is `cells` 32 and `in_use` [lowest, average, highest] with the average above 0; a world without memory:
  `cells` 0, `in_use` None; the page's Brain list has `["memory", "Memory"]` and `["notebook", "Notebook in use"]` and
  fills them from `now.memory`. Run `python -m unittest tests.test_memory` → FAIL (no `memory` in `world_now`).
  Done: 3 new, FAIL (KeyError `memory`; the tiles not in the Brain list).
- [x] Step 2: the change. Run `python -m unittest tests.test_memory tests.test_live_groups tests.test_viewer
  tests.test_same_world` → OK.
  Done: OK (159).
- [x] Step 3: in the browser pane, a half-size world with memory (radius 18.5, 100 creatures) for about 300 steps: the
  Brain group shows Memory 32 and Notebook in use with numbers; a screenshot; the pane closed.
  Done: Memory 32, Notebook in use 0.19 (min 0.05, max 0.35); found the empty panels Step 3b fixes.
- [x] Step 3b (amendment, the owner 2026-11-30: "Yes, finish it"): the Brain list also feeds the gene charts (Live's
  heatmaps, the Species page's gene charts and card, and `geneCategory`), where the two tiles showed as empty panels.
  Tests first: `GENE_GROUPS` (the Genes group without `NOT_GENES`: memory, notebook) holds exactly the genes; the four
  places draw from `GENE_GROUPS` (no other `name === "Genes"` lookup); now.json's keys include `memory`
  (`tests/test_gene_categories.py`, `tests/test_history_groups.py`, `tests/test_evolve_runs.py`, `tests/test_memory.py`).
  Run → FAIL. Then the change in `src/viewer.html`; run those four files and `tests.test_live_groups` → OK; then
  `python scripts/run_tests.py` → OK (any file past the limit run alone, said plainly); the pane shows no empty
  Memory/Notebook panel in the gene charts.
  Done: FAIL first (no `GENE_GROUPS`), then OK (68 and 19); `tests.test_viewer` also pinned the old name, now
  `GENE_GROUPS`: OK (132). The suite: 37 files OK within its 300 s, then over the limit (an old resumed world was
  using a core); the other 24 files run alone: OK (182 + 246, after the `test_viewer` pin). Pane: tiles Memory 32,
  Notebook in use 0.20; no Memory or Notebook panel among the gene charts.
- [x] Step 4: commit "Memory on the Live page" (plan marked in the same commit); `git show --stat HEAD` shows only the
  files above and the three test files of Step 3b.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The numbers | `python -m unittest tests.test_memory` | `OK` |
| 2 | Page and world unchanged otherwise | `python -m unittest tests.test_live_groups tests.test_viewer tests.test_same_world` | `OK` |
| 3 | Seen on the page | the browser pane screenshot of Step 3 | Memory 32, Notebook in use with min and max |
| 4 | One commit | `git show --stat HEAD` | the plan, spec untouched, `src/evolve.py`, `src/viewer.html`, `tests/test_memory.py` |
