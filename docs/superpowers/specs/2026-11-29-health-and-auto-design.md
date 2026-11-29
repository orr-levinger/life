# Health, honest corpses, and an Auto that moves every knob together

**Date:** 2026-11-29. **The owner's words:** "maybe biting gives 0 energy back and it takes 0 energy of the creature.
Creatures have another parameters which called ... health ... when a creature dies, all the energy it has is available
for the eater ... this should slowly evolve to bigger and bigger creatures"; "health should heal slowly over time ...
a gene for how fast the creature heals, with a trade-off ... max health relative to size ... the more energy a creature
has, the faster it heals"; on the fight numbers (health 50 × weight): "ok build and fix all the other issues we had".
On Auto: "nudges are all moving relatively the same ... allow to keep raising all the knobs, even like 10 times ...
just the costs of energies should have some max value per parameters"; to "one nudge moves every knob together by the
same 2 %": "Yes, yes. What you say sounds correct."

## Why

Meat eaters still made energy from nothing: every death left a corpse worth 40 × size whatever the dead had, eaten × 2.
Corpses were drawn by their energy (huge). Auto turned one knob a nudge in a fixed order; costs moved 1 % of nature a
nudge, fruit fell to its floor in two nudges; its hint text said "toward 64" (the target is 480).

## World rule changes (each the owner's, quoted above)

1. **Health.** Each creature has health; its most is `health` (50) × its weight (size³). A hit takes health, never
   energy: `attack_damage` (10, a rule, no longer a cost Auto turns) × the hitter's weight^0.7 × (1 + meat gut × diet
   bite) × (1 + 2 × strike on a strike) × (1 − armour × armour strength). The hitter gets nothing from a hit. A creature
   dies when its health or its energy reaches 0 (a death by a hit counts as "attack").
2. **Healing.** After `heal_wait` (20) steps without a hit, a creature heals each step: `heal_rate` (0.01) × its Healing
   gene × how full its tank is × its weight^-0.25 × its most health; each health point healed costs `heal_cost` (1)
   energy. **The Healing gene** (0–1; a newcomer 0–1): living × (1 + 0.3 × Healing).
3. **Honest corpses.** A corpse holds the energy the dead creature had (none from hunger: no corpse); it is drawn and
   reached at the dead body's own size; it lasts `corpse_steps` × its size. The `corpse_energy` rule is removed.
4. **Meat.** A bite of meat takes `meat_value` (2) × a bite of plants from the meat and gives the eater its meat gut ×
   what it took: meat is eaten twice as fast, never worth more than it held.
5. **Auto.** One nudge moves every knob together by `auto_nudge` (2 %): food and lifespan ÷ 1.02, costs × 1.02. Costs
   stop at nature; food and lifespan have no hard end Auto stops at (their hard ends: a hundredth of today's start).
   Easier takes the newest harder nudge back. The difficulty is how many such nudges harder than the start the food and
   life knobs are. The 1 % least step (`auto_least_nudge`) is removed.

## Drawing and page

Corpses drawn at the dead body's size. The Healing gene on every screen (the every-gene test holds it). The Auto hint
reads its real target from the world's rules.

## How it is proven

- Tests: a hit lowers health only; the hitter gains nothing; health 0 kills and the corpse holds the victim's energy;
  hunger leaves no corpse; healing waits 20 steps, then heals at the rate and pays its energy; the Healing gene's living
  cost; a meat bite takes twice, gives meat gut × what it took; Auto moves every knob 2 % at once, stops costs at nature,
  takes back the newest nudge; the difficulty counts nudges; the fruit knob never collapses.
- Energy is never made: a test world with only hunting and corpses (no plants), where the total energy of creatures and
  foods only falls.
- The fight table of the spec reproduced from the world's own code (`price`-style numbers for two creatures).
- A half-size check world, then the owner's Mac.
