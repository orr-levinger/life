# A reloaded world keeps its costs exactly: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** a reload keeps every saved cost exactly. A cost above today's maximum raises that world's own top to fit it,
and Auto never cuts it.

**Architecture:**
- **`src/rules.py`:**
  - Adds `RULES += tuple(Rule(f"cost.{name}.top", "costs", f"{words}: the dearest it can be", value, 0.0, 100.0 * value) for name, value, words in COSTS)`.
  - In `check`, a cost's highest allowed value is `rules.get(f"cost.{name}.top", found.high)`.
- **`src/dial.py`:** `knobs_of(rules)` gives a cost knob `hardest=rules.get(f"cost.{name}.top", k.hardest)`.
- **`src/saves.py`:**
  - `_costs_kept(rules)` sets `rules[f"cost.{n}.top"] = rules[n]` for every cost whose value is above its top.
  - `load_world` calls it right after the rules are built.
- **`src/viewer.html`:** `updateCosts` sets each cost slider's `max`, its `step` (top ÷ 300) and its "dearest · …"
  label from `` rules[`cost.${name}.top`] ``. Until the rules arrive, it falls back to `cost.high`.

**Tech Stack:** Python `unittest`; the page's JavaScript.

**Spec:** `docs/superpowers/specs/2026-12-03-reload-keeps-costs-design.md`. The owner, 2026-12-03: "Reload should set
the world exactly as it was", then "Yes" to the rule change.

## Global Constraints

- A new world's rules and costs are unchanged: every `cost.<name>.top` starts at today's nature.
- A saved cost is never changed by a load.
- One commit per task.

## Review Focus

- **Nowhere else holds a cost to today's nature.** Check every use of `Knob.hardest` for a cost, and every use of a cost
  rule's `high`.
- **A save from before costs were rules** (the `TODAY_COSTS` path in `load_world`) also keeps its costs, through the
  same `_costs_kept`.

### Task 1: Each world's own cost tops

**Files:** `src/rules.py`, `src/dial.py`, `src/saves.py`, `src/viewer.html`; tests `tests/test_saves.py`,
`tests/test_dial.py`, `tests/test_rules.py`, `tests/test_viewer.py`.

**Interfaces:**
- the rules `cost.<name>.top`;
- `_costs_kept(rules: Rules) -> None`;
- `knobs_of(rules)` and `check(rules, name, value)`, which keep their signatures.

- [x] **Step 1: tests first.** Add the four tests of the spec's "Tests that change".
- [x] **Step 2: run them before the change.** Run
  `python -m unittest tests.test_saves tests.test_dial tests.test_rules tests.test_viewer -k top`. All four must FAIL:
  - there is no `cost.eat_miss.top` rule;
  - the knob's hardest end is still nature;
  - `check` refuses 0.3;
  - `updateCosts` has no `.top`.
- [x] **Step 3: the change**, as in Architecture. Run
  `python -m unittest tests.test_saves tests.test_dial tests.test_rules tests.test_viewer tests.test_control`. It must
  give `OK`.
  - Added in this step (general-coding-standards 36: a test the plan missed): two older tests in `tests/test_saves.py`
    stated the old rule. `test_a_save_from_older_code_goes_on` checked that Auto cut a cost to nature; it now checks
    that the save's bump cost (0.5, above nature) is kept. `test_rules_are_kept_in_a_save` expects the test world's
    older costs to raise their tops (`_costs_kept`). Result: the five files `OK` (249 tests, then `tests.test_saves`
    26 tests `OK` after the update).
- [x] **Step 4: checked on a hand-made save.**
  - Write a small world with `eat_miss` 0.441 to `runs/costs_check`, using a script in the scratchpad.
  - Serve it on this worktree's code (port 8772), and open Live in the browser pane.
  - The eating-at-nothing slider must show 0.441 and "dearest · 0.441".
  - Close the pane, stop the server, and delete `runs/costs_check`.
  - Done 2026-12-03:
    - a 200-step world was run and its save edited to `eat_miss` 0.441, then resumed (a resume needs a save inside a
      run folder, and the page needs dated folder names, so the folders were `runs/20261203-235900-5-instinct` and
      `-235901-`, both deleted after);
    - Auto looked at steps 250 and 500 and `eat_miss` stayed 0.441;
    - in headless Chromium (this box's pane is hidden), the slider showed 0.441, max 0.441, "dearest · 0.441", and
      bumping a rock still "dearest · 0.200"; the screenshot was sent to the owner.
- [x] **Step 5: commit "A reloaded world keeps its costs exactly".** Check `git show --stat HEAD`: it must show only the
  eight files above and this plan.

### Task 2: All tests, pushed

- [x] **Step 1: all tests.** Run `python scripts/run_tests.py`. Files over its 300 s limit are run alone, 4 at a time,
  and that is said plainly. Every file must be `ok`.
  - Done 2026-12-03: the suite stopped at its 300 s limit with 25 files `ok` and none failed; then all 67 files were
    run alone, 4 at a time: all 67 `ok`.
- [x] **Step 2: push, after the owner's yes.** Push `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`.
  - Done 2026-12-03, after the owner's "push": both branches `ce08143..fe2c4e1`; `git log origin/master -1` shows
    fe2c4e1, on top of Task 1's d0928db.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Saved costs kept; Auto holds a cost to its world's top; the owner's check uses it | the four tests | `OK`, after a FAIL in Step 2 |
| 2 | The slider shows the world's top | Task 1 Step 4 | 0.441 and "dearest · 0.441" |
| 3 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 4 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 1's commit |
