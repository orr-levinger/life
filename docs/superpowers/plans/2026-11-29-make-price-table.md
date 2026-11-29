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

**Spec:** `docs/superpowers/specs/2026-11-29-make-price-table-design.md`. Approved by the owner, 2026-11-29: "Yes, build it".

## Global Constraints

- The world's numbers come from the world's code (no copy in the page). Nothing in the world changes. One commit.

### Task 1: The price table

**Files:** Modify `src/creature.py`, `src/viewer.py`, `src/viewer.html`; create `src/price.py`. Tests:
`tests/test_price.py` (new), `tests/test_viewer.py`.

- [x] Step 1: tests first: `price` of a creature with every gene set: its living total equals the energy one EAT-at-nothing
  step takes less the eating miss (on land; in water), its cruise and top moves equal one such move's cost, its attack
  equals one attack's cost; Make calls `/price` and draws the table. Run `python -m unittest tests.test_price
  tests.test_viewer` → FAIL.
  Done: FAIL (`No module named 'src.price'`; no `make-price`; `/price` refused).
- [x] Step 2: the changes. Run `python -m unittest tests.test_price tests.test_viewer tests.test_same_world
  tests.test_world_rules tests.test_body_genes` → OK.
  Done: `Ran 216 tests … OK`; the recorded world matches (the living cost split into named parts, its total the same
  multiplication); `move_cost`, `lunge`, `hit` are the world's own and the table's.
- [x] Step 3: a half-size check world: Make with a small grazer and a big hunter (screenshots); the world, its viewer
  and the pane left as the owner wants them.
  Done: a size-1 grazer: living 0.038 a step (body 38 %, stamina 33 %, brain 12 %), a full tank 4,321 steps on land;
  a size-4 striker: 0.877 (body 37 %, stamina 33 %, strike 21 %), 11,976 steps; screenshots sent.
- [x] Step 4: `python scripts/run_tests.py` → OK under 300 s (or each file OK alone, said plainly); commit "Make: what
  a creature costs and can do". Pushed when the owner says so.
  Done: no failure; over 300 s with the check world on the box; alone: `Ran 133 tests … OK`, `Ran 47 tests … OK`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The table is the world's own numbers | Step 1's tests | `OK` |
| 2 | Make shows it | Step 3's screenshots | the table changing with the genes |
| 3 | Nothing else changed | `python -m unittest tests.test_same_world` | `OK` |

Anything not done or not proven is reported as such, first.
