# Pick a save from any chart, running or ended

**Date:** 2026-11-29. **The owner's words:** in History, an ended world's charts: "what happened to load from point in
time"; "we could pick a time from the graphs!!!"; "clicking at a chart should find the enwarest saved moment and allow me
to jum to it".

## Today

A click on a chart works only for a running world (Live, since 2026-11-27): it finds the save at or before the step and
offers "Go back" (the world saves, stops, and a new world goes on from that save). An ended world (History) has only the
Saves list ("Start a new world from this save").

## The change

- A click on any chart, of a running world or an ended one, finds the **nearest** save to the step clicked (either side;
  a tie: the earlier) and marks the step on the charts.
- A running world: "Go back to step N", as today (the world saves and stops; a new world goes on from save N).
- An ended world: "Start a new world from step N" (as the Saves list does, in Auto), then Live.
- The bar says "Click a chart to pick the nearest save" on both.

## Done means

`nearestSave` picks the nearest save (tests, including a tie and a click past the last save); a chart of an ended world
takes clicks; both buttons send what they did before; the whole test suite passes.
