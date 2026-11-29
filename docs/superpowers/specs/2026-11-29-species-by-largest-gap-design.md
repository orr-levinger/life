# Species told apart by their largest gene difference

**Date:** 2026-11-29. **The owner's words:** "two creatures could have all the same genes, but one is aquatic completely,
one is totally land creature, and they would count the same species because the total distance is too low ... a tiny
animal could be the same species as a huge animal"; "I think the total difference in all genes cannot be greater than
10%"; to "the largest single gene difference, at most 10 %": "Yes, do the fix make it as similar to how it's in nature as
possible."

## Why

Today two creatures are close kin when their genes differ by at most `species_apart` (0.1) **on average**, each gene a
share of its range, over the genes others see and the body's own (25 genes, `src/species.py` `_apart_table`). One gene
fully different weighs 1/25 = 4 %: gills 0 against gills 1, or size 1 against size 8, stay one species.

## In nature

A species is the creatures that can breed together. Ours have one parent, so the nearest stand-in is a gap: a group is a
species apart when it differs from the rest by a jump in a heritable trait (a fin for a leg, a mouse for an elephant)
with no in-betweens linking them, and it descends from the species it left. The tree keeps descent already (a split
species' daughters); what changes is the gap.

## The change

- Two creatures are close kin when **every** gene differs by at most `species_apart` (10 %) of its range (the largest
  single difference, not the average).
- Unchanged: a species splits only when a group of at least `species_group` (5) is cut off from the rest with no chain of
  close kin linking them (single linkage: a population that changes gradually, its in-betweens alive, stays one species);
  the biggest group keeps the name; a split is a daughter species in the tree.
- Examples: gills 0 against 1 → 100 % apart: two species (if each side has 5); size 1 against 8 → 100 %: two species;
  every gene 5 % apart → one species; gills in steps of 8 % from 0 to 1, all alive → one species (a chain).

## Arithmetic

A baby's changed gene moves by up to its parent's mutation size of the range (newcomers 1-10 %, at most 20 %): a single
mutant can be more than 10 % from its parent, but alone it is no species (it needs 4 more cut off with it). More species
than today are expected; `species_apart` stays on the Rules page.

## Done means

The four examples hold in a test (`src/species.py` look); the Rules page's words say "largest difference of any one gene";
the whole test suite passes; pushed when the owner says so.
