# Health, Honest Corpses, and Auto Together, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Hits take health, not energy; wounds heal slowly by a gene; corpses hold only what the dead had; meat is
eaten faster, never worth more; Auto moves every knob together by 2 %.

**Architecture:** `src/body.py`: `max_health(size, rules)`, `hit_scale(size)` (weight^0.7, as the bite), `heal_scale`
(weight^-0.25). `src/rules.py`: rules `health`, `heal_wait`, `heal_rate`, `heal_cost`; `attack_damage` a plain rule
(out of `COSTS`); `corpse_energy` and `auto_least_nudge` removed; `auto_nudge` 0.02; the Healing gene; knobs' hard ends
a hundredth of today's start for food and life. `src/creature.py`: `health`, `since_hit`, `healing`; `hit()` by
`hit_scale`; `_attack` takes health; healing in `apply_action`; living × (1 + 0.3 × healing); `_eat` of meat. `src/world.py`:
death by health; `kill` leaves the dead's energy (none at 0); the Healing gene for newcomers and babies. `src/saves.py`:
health, since_hit, healing kept; a save of before converted. `src/dial.py`: `Knob.nudged` multiplicative only; `_harder` /
`_easier` move every knob; `difficulty` the food and life knobs' nudges. `src/evolve.py`, `src/viewer.html`,
`src/static/beasts.js`, `src/static/planet.js`: the gene on every screen; corpses at body size; the hint's target.

**Tech Stack:** Python 3.12 (unittest), JavaScript.

**Spec:** `docs/superpowers/specs/2026-11-29-health-and-auto-design.md`. Approved by the owner, 2026-11-29: "ok build and
fix all the toher issues we had" (after the fight table with health 50 × weight). Not in this plan (no yes yet): organ
costs as shares of living; how species start.

## Global Constraints

- Energy is never made by a hit, a corpse or a bite (a test holds it). One commit per task. Tests small; suite < 300 s.

### Task 1: Health, healing, honest corpses, meat

**Files:** `src/body.py`, `src/rules.py`, `src/creature.py`, `src/world.py`, `src/saves.py`, `src/evolve.py`,
`src/price.py`, `src/viewer.html`, `src/static/planet.js`. Tests: `tests/test_health.py` (new) and the older tests that
hold the old hit and corpse.

- [x] Step 1: tests first (`tests/test_health.py`): hit takes health only; hitter gains nothing; health 0 kills, corpse =
  victim's energy, at its body's size; hunger: no corpse; healing waits 20 steps then heals by the formula and pays;
  Healing's living cost; a meat bite takes 2 × a plant bite, gives meat gut × it; the fight table's hits (size 1 vs 1:
  3; size 4 vs 4: 9); energy never made in a world of hunting and corpses only. Run → FAIL.
  Done: FAIL (no `health`, no `heal_wait`; a starved one left a corpse; 5 hits for 3; the hunting-only world went
  from 1,029 to 1,093 energy on the old code).
- [x] Step 2: the changes; `python scripts/record_same_world.py` (the world changes on purpose). Run `python -m unittest
  tests.test_health tests.test_world_rules tests.test_guts tests.test_diet tests.test_body_genes tests.test_critters
  tests.test_saves tests.test_price tests.test_species tests.test_viewer tests.test_same_world` → OK.
  Done: `Ran 159 tests … OK` and `Ran 198 tests … OK` (with `test_costs`, `test_rules`, `test_exam`,
  `test_scoreboard`, `test_kin`). The older tests that held a hit taking energy, corpses worth 40 × size, a starved
  body's corpse, and attack damage as a cost now hold the new rules; the Healing gene is on Live, Make, Species and
  in the Latin names; Make's table shows health and healing; the drawer shows health.
- [x] Step 3: commit "Health, healing and honest corpses".

### Task 2: Auto moves every knob together

**Files:** `src/dial.py`, `src/rules.py`, `src/saves.py`, `src/viewer.html`. Tests: `tests/test_dial.py`.

- [ ] Step 1: tests first: one harder nudge moves every knob 2 % (food ÷ 1.02, costs × 1.02); costs stop at nature;
  fruit from 0.02 takes 115 nudges to 0.002, never 2; easier takes back the newest nudge; the difficulty counts nudges;
  the hint names the world's target. Run → FAIL.
- [ ] Step 2: the changes. Run `python -m unittest tests.test_dial tests.test_costs tests.test_saves tests.test_evolve_runs
  tests.test_viewer` → OK.
- [ ] Step 3: a half-size check world for 3,000 steps: hunts and kills happen, corpses at body size, energy in check;
  screenshots; `python scripts/run_tests.py` → OK under 300 s (or each file OK alone, said plainly); commit "Auto moves
  every knob together". Pushed when the owner says so.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Health and honest corpses | Task 1's tests | `OK` |
| 2 | Energy never made | the hunting-only world test | total energy only falls |
| 3 | Auto together | Task 2's tests | `OK` |
| 4 | It runs | Task 2 Step 3 | kills, body-sized corpses, screenshots |
| 5 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
