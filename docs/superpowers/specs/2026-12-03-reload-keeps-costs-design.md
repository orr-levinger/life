# A reloaded world keeps its costs exactly

## The goal, in the owner's words

2026-12-03, on a reloaded world whose costs were no longer in step: "Reload should set the world exactly as it was".
The owner then approved this change to a world rule with "Yes": a reload keeps every cost exactly as it was saved, and
a saved cost above today's maximum raises that world's maximum to fit it.

## What happened (measured 2026-12-03, from S3 `mac/20261203-171548-1-learning/world.db` and the save `mac/20261128-083347-1-learning/saves/step-0318624.npz`)

- The world began before 2026-11-27, when costs had no maximum. Auto had pushed several of them above today's maximums.
- On 2026-11-28 at 08:33 it was resumed at step 310,000, on code where each cost has a maximum (its "nature").
  - The reload itself kept its costs. At step 310,500 eating at nothing was still 0.441.
  - Auto's first look after the reload, at step 316,500, cut eight costs to their maximums. `Dial.review` calls
    `within_ends`, which holds each cost to its knob's hardest end, and that end is always today's nature.

| Cost | Before (step 310,500) | After Auto's first look (step 316,500) |
|------|------------------------|-----------------------------------------|
| Eating at nothing | 0.441 | 0.1 |
| Bumping a rock | 0.766 | 0.2 |
| Attack | 1.158 | 1.0 |
| Seeing | 0.0045 | 0.0009 |
| Hearing | 0.0047 | 0.0009 |
| Each neuron | 0.0013 | 0.0006 |
| Stealth | 0.6615 | 0.3 |
| Armour | 0.51 | 0.3 |

- Living (0.04) and moving (0.24) were under their maximums, so they were not cut. That is why they now sit apart from
  the rest.
- The 2026-12-03 reload of step 318,624 kept its costs as saved. By then they had already been cut.

## The design

- **Each world has its own top for each cost.**
  - A new rule `cost.<name>.top` exists for each of the 14 costs, in the "costs" category.
  - Its start is today's nature, so a new world is unchanged.
  - Its range is 0 to 100 × nature.
- **Auto's ceiling is the world's top.**
  - `knobs_of(rules)` gives each cost knob its world's `cost.<name>.top` as its hardest end (nature when the rule is
    missing).
  - `within_ends`, `_move_all` and `_turn` then hold a cost to its world's top, with no change of their own.
- **A load keeps every saved cost.**
  - `load_world` raises a cost's top to its saved value whenever the saved value is above it, through one function,
    `_costs_kept(rules)`.
  - A saved cost is never changed.
- **The owner's change is checked against the world's top.**
  - `check(rules, "<cost>", value)` refuses a value above `rules["cost.<name>.top"]`, instead of above today's nature.
  - The owner may change a top on the Rules page. A top lowered below its cost brings the cost down at Auto's next
    look, as an owner-narrowed end does today.
- **The sliders show the world's top.**
  - On the Live page, each cost slider's maximum, its step (top ÷ 300) and its "dearest · …" label come from
    `cost.<name>.top` in the world's rules.
  - They fall back to nature until the rules arrive.

## Out of scope

- **The running world's costs.** They were cut on 2026-11-28, and no save from before step 316,500 is on S3. This
  change keeps them from being cut again. Putting the old values back would be done by the owner, by hand, on the
  sliders, once the tops allow it.
- **Other changes a reload brings.** These are rules born after the save, which start at their start values, such as
  grass by patch.
- **The food and life knobs.** Their ends are already world rules.

## Tests that change

- **`tests/test_saves.py`, `test_a_reload_keeps_costs_above_todays_top`:**
  - Saves a small world whose eating-at-nothing cost is 0.441, then loads it.
  - The loaded rules have `eat_miss` 0.441 and `cost.eat_miss.top` 0.441.
  - After one `Dial.review` at the target number alive, `eat_miss` is still 0.441.
- **`tests/test_dial.py`, `test_a_cost_is_held_to_its_worlds_top`:**
  - With `cost.step_cost.top` at 0.2, the step-cost knob's hardest end is 0.2.
  - A harder nudge from 0.15 gives 0.153.
- **`tests/test_rules.py`, `test_a_cost_is_checked_against_its_worlds_top`:**
  - `check` refuses `eat_miss` 0.3 when the top is 0.1.
  - It accepts `eat_miss` 0.3 when the top is 0.441.
- **`tests/test_viewer.py`, `test_cost_sliders_follow_the_worlds_top`:** `updateCosts` reads `` `cost.${name}.top` `` and
  sets the slider's `max`.

## Done means

- The four tests fail before the change and pass after it.
- Every test file passes.
- The Live page of a world loaded from a hand-made save with `eat_miss` 0.441 shows that slider at 0.441, with
  "dearest · 0.441".
- Pushed, after the owner's yes.
