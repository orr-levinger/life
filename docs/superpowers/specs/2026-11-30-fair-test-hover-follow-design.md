# A fair intelligence test, a clean chart hover, and Follow in Live: design

## Goal (the owner's words, 2026-11-30)

- "this graph cant be right it shows random is better or just as good as the learners and i can see they are smart and
  steer to food!" Then, to the choice: "Test at world's costs".
- "the hovering over the line show irrelevant information and wrong information! this is on all charts!"
- "if i pick a creature from the species page and click follow live it doesnt work! its just takes me to the general
  live view".

## 1. The test at the world's costs

**What was measured** (a read-only run on the plain comparison world's save at step 20,000, 20 creatures, the test as
it is): the brains made 1,075 bites against the wanderers' 385 and steered to food 0.18 against 0.01, yet spent 43,977
energy against 10,165 while walking the same distance (149 against 148). Their moves cost 39,227 of it: about 16 a move
step against about 1 for a wanderer. The test charges its own fixed costs (moving 1.0 per unit, sprinting ×
(speed ÷ cruising) to the power 2, the costs of before 2026-11-27), while the world they live in had moving at 0.064 and
the sprint power at 0.16 (Auto sets them): they learned to run to food, and the test fines exactly that.

**The change.** The test world takes every cost from the living world's rules at the moment of the test (all of
`COST_NAMES`: living, moving, sprinting, eating at nothing, bumping, attacking, seeing, hearing, neurons, stealth,
armour, eye pixels, guts, breathing). Brains and wanderers pay the same costs, so the comparison stays fair. Everything
else of the test stays fixed: its planet, food, lifespans, bodies, length, how many take it.

The rules `exam_move_cost` and `exam_step_cost` are no longer used: they are removed, and a save of before drops them
on load (a converter, as `_learning_genes` drops the old learning rules).

**What it means for the charts.** Scores from now on are taken under the world's costs of their moment: a world whose
costs Auto raised gives its brains a harder test, as their own world is. The scores already recorded stay as they were
(the History shows them as they happened); a chart that spans the change has the old scores before it.

## 2. The chart hover

**What it does now** (`drawPanel`, src/viewer.html): it lists the step, each line's value, the number's parts, and then
every knob change of Auto or the owner in that chart point (for example "Critters at most 62.2 → 61.0, … hunters on, by
Auto"); and it is placed beside the mouse but never past the right edge, so when it is wider than the room left it is
pushed off the left edge and its names are cut off (the owner's screenshot shows "0.09 0.09" without names).

**The change.** On every chart: the hover shows the step, then each line's name and value (and the parts or the youngest
and oldest where the chart has them); no knob changes. It sits right of the mouse, or left of it when there is no room,
and always whole inside the chart. The owner's own knob changes are still marked on the chart as today.

## 3. Follow in Live from the Species page

**What it does now:** the creature's drawer has "Follow in Live": it opens Live, jumps into the running world if needed,
and follows the creature's id. The owner sees the general Live view instead. The cause is not yet proven; a likely one:
right after jumping in, the first picture of the world may not hold the creature yet, and the check "a followed
creature not in the picture has died" (`if (camera.follow !== null && !picture.creatures.some(...)) follow(null)`) ends
the following at once.

**The change.** First reproduce it in the browser pane (a half-size running world; Species → a creature → Follow in
Live) and prove the cause with what the page holds then. Then a test that fails for that cause, then the fix: the
creature picked is followed in Live, with its name shown, as when picked in Live itself.

## Out of scope

Recomputing past scores; any other change to the test; the History's own knob-change marks.

## How each is checked

1. A test: the test world's costs equal the living world's costs (a changed `move_cost` and `sprint_power` reach it);
   brains and wanderers pay the same; a save with `exam_move_cost`/`exam_step_cost` loads without them. The 20,000-step
   save again: the brains' score above the wanderers'.
2. Tests of the page: the hover's text has no knob changes; its place is clamped inside the chart. In the pane: hover a
   chart near its left and right edges: whole, names shown.
3. The reproduction in the pane, the failing test, then the pane again: Follow in Live follows the creature.

## Done means

The three work as above, the tests pass (the suite, or each file past the limit alone, said plainly), nothing pushed
until the owner says so.
