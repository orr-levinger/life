# Bigger mutations while species are few

**Date:** 2026-11-29. **The owner's words:** "Basically we should allow huge mutations when diversity is low"; to the
table below: "Yes the table u shows".

## The change

A baby's changed gene moves by up to its parent's mutation size × **(1 + `mutation_boost` × (`soup_species` − species
alive) / `soup_species`)** of the gene's range, either way (today: × 1); none above at `soup_species` (10) species or
more. `mutation_boost` is a new rule, 4 (0-20). The species count is the last chart point's (before the first: 1, first
life).

| Species alive | Multiplier | A gene change, mutation size 5 % |
|---|---|---|
| 1 | × 4.6 | up to 23 % of its range |
| 2 | × 4.2 | up to 21 % |
| 5 | × 3 | up to 15 % |
| 10+ | × 1 | up to 5 % |

Unchanged: how many genes a baby changes (its parent's `mutations`), the whole-number genes (one more or fewer), the
brain weights' change, `gene_min_change`. In nature: a small, uniform population's rare big mutations open new branches.

## Arithmetic

With species split at a 10 % gap in any gene, 1-2 species and changes up to 21-23 %: a mutant line that keeps its jump
and reaches 5 is a new species; at 10 species mutation is back to today's.

## Done means

At 1 species a changed gene can move up to 4.6 × its mutation size; at 10, no more than × 1; the rule on the Rules
page; the whole test suite passes.
