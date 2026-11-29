# Genes in Four Categories, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Body, Brain, Behavior, Mutations on every page that lists genes.

**Architecture:** `src/viewer.html`: `LIVE_GROUPS`' Genes part in the four; `geneCategory(gene)` (from it, by
`TILE_GENES` and `RULE_GENE`) for the Rules table, `GENE_BOXES` (Make, the followed creature) and the species card and
drawer lines. Tests: `tests/test_gene_categories.py` (new); `tests/test_live_groups.py` (its headings).

**Tech Stack:** JavaScript, Python 3.12 (unittest; node for the page's lists).

**Spec:** `docs/superpowers/specs/2026-11-29-gene-categories-design.md`. Approved by the owner, 2026-11-29: "yes".

## Global Constraints

- One commit. Nothing in the world changes. Suite < 300 s or each file alone, said plainly.

## Review Focus

Every gene in exactly one category, in every place.

### Task 1: The four categories

**Files:** `src/viewer.html`. Tests: `tests/test_gene_categories.py` (new), `tests/test_live_groups.py`.

- [ ] Step 1: tests first: `LIVE_GROUPS` Genes = Body, Brain, Behavior, Mutations with the spec's genes, every gene of
  `GENE_TILES` once; `geneCategory` gives each gene's; the Rules table, `drawMakeSliders`, `drawGenes`, `speciesCard`
  and `creatureDrawer` group by it. Run → FAIL.
- [ ] Step 2: the changes. Run `python -m unittest tests.test_gene_categories tests.test_live_groups
  tests.test_history_groups tests.test_viewer` → OK; the page parses (`node --check`).
- [ ] Step 3: a half-size check world: Live, Rules, Make and a species card show the four (screenshots; the pane
  closed); `python scripts/run_tests.py` → OK (or each file alone, said plainly); commit "Genes in four categories".
  Pushed when the owner says so.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The four, everywhere | `python -m unittest tests.test_gene_categories` | `OK` |
| 2 | It shows | Task 1 Step 3 | screenshots |
| 3 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
