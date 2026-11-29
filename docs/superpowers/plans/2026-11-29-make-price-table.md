# Make: What a Creature Costs and Can Do, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make shows, for the genes on its sliders, what each action costs a step and what the creature can do.

**Architecture:** `src/creature.py`: `living_parts(world) -> Dict[str, float]` (the multiplication `apply_action`
charges, kept as its parts; `apply_action` charges their total × the home factor). `src/price.py` (new):
`price(genes, rules) -> Dict` builds a `Creature` (genes set, `refresh_body`), and with a small stand-in world
(the rules' costs, land or water) returns living parts, moving (cruise, top), attack cost and damage, eating at
nothing, and its abilities. `src/viewer.py`: `POST /price` `{run, genes}` with the run's rules. `src/viewer.html`
Make: a table beside the body, redrawn (debounced) as a gene moves.

**Tech Stack:** Python 3.12 (unittest), JavaScript.

**Spec:** `docs/superpowers/specs/2026-11-29-make-price-table-design.md`.

## Global Constraints

- The world's numbers come from the world's code (no copy in the page). Nothing in the world changes. One commit.

### Task 1: The price table

**Files:** Modify `src/creature.py`, `src/viewer.py`, `src/viewer.html`; create `src/price.py`. Tests:
`tests/test_price.py` (new), `tests/test_viewer.py`.

- [ ] Step 1: tests first: `price` of a creature with every gene set: its living total equals the energy one EAT-at-nothing
  step takes less the eating miss (on land; in water), its cruise and top moves equal one such move's cost, its attack
  equals one attack's cost; Make calls `/price` and draws the table. Run `python -m unittest tests.test_price
  tests.test_viewer` → FAIL.
- [ ] Step 2: the changes. Run `python -m unittest tests.test_price tests.test_viewer tests.test_same_world
  tests.test_world_rules tests.test_body_genes` → OK.
- [ ] Step 3: a half-size check world: Make with a small grazer and a big hunter (screenshots); the world, its viewer
  and the pane left as the owner wants them.
- [ ] Step 4: `python scripts/run_tests.py` → OK under 300 s (or each file OK alone, said plainly); commit "Make: what
  a creature costs and can do". Pushed when the owner says so.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The table is the world's own numbers | Step 1's tests | `OK` |
| 2 | Make shows it | Step 3's screenshots | the table changing with the genes |
| 3 | Nothing else changed | `python -m unittest tests.test_same_world` | `OK` |

Anything not done or not proven is reported as such, first.
