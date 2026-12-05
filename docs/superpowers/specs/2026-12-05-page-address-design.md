# The page's address says where you are

## The goal, in the owner's words

2026-12-05, after "It's running now!!" when S3 showed no new steps and neither side could say which world the page was
on: "Add to the url on each page what we are in". Then: "make the URL much more detailed. Like if I'm in the live, I
should see what version I'm in, every page, ... species, ... rules, history, what world ID. ... As detailed as possible
without overdoing it."

## What there is today (read from `src/viewer.html` and `src/viewer.py`, 2026-12-05)

- The address holds only the page: `show(next)` writes `#history`, `#rules`, `#species`, `#make` or `#` (Live), and the
  page reads it once at load (`let view = ...[location.hash]`).
- What each page is on lives in the page's variables: Live's `watching.name` (the world jumped into), `camera.follow`
  (the followed creature) and `camera.view` (above, eyes, pixels); History's `picked` (the world picked in the list);
  Rules: the running world (`drawRules`), or the next new world's rules when none runs; Species: `speciesRun.name`,
  `speciesPicked` (the open card) and `creaturePicked` (the creature open in the card); Make: `made.run`.
- The page server does not say which code it runs.

## The design

1. **The code's version.** The page server reads its checkout's commit once, at its first `/version` request
   (`git rev-parse --short HEAD` in its own folder, cached; "unknown" when git fails, said in the server's log), and
   answers `/version` with `{"commit": "f96060b"}`. The page fetches it once at load.
2. **One address, written from one function.** `pageAddress(state)` builds the address from what the page is on:
   `#<page>?v=<commit>&world=<name>` and, when set:
   - Live: `follow=<creature id>`, `eyes=<above|eyes|pixels>` (only with `follow`);
   - Species: `species=<id>`, `creature=<id>`;
   - Rules: `world=next` when no world runs.
   Empty parts are left out. `writeAddress()` puts it in the address bar with `history.replaceState` (no new browser
   history entry), from `render()` and from each place that changes one of the parts (jump in and out, follow and stop
   following, the eye buttons, a species card, a creature in it, a History row picked).
3. **Opening an address brings you there.** `readAddress(hash)` gives `{page, v, world, follow, eyes, species,
   creature}`. At load the page goes to that page; for its world:
   - Live: jumps into the world if it is running, then follows the creature once the first picture has it (with the
     eyes view), as the Species drawer's "Follow in Live" already does;
   - History: picks that world in the list;
   - Species: opens that world (the `speciesWanted` path the follow bar uses), its card, and the creature in it;
   - a world or a creature that is gone is skipped, and the address is rewritten from what the page is on.
   `v` is only shown, never acted on.

## Out of scope

- History's filters and sort, Make's sliders, chart zoom, the step (it moves every second).

## How it is checked

- `tests/test_viewer.py` (node):
  - `pageAddress` for Live with a world, a followed creature and the eyes view; Species with a world, a species and a
    creature; Rules with no world (`world=next`); History; an empty part left out; a world name with characters an
    address escapes.
  - `readAddress(pageAddress(x))` gives back `x`; `readAddress("")` gives Live and nothing else; `readAddress("#history")`
    (an address of before) gives History.
  - the page calls `writeAddress()` in `render()`, in `follow(`, in `speciesCard(` and where a History row is picked.
- `tests/test_viewer.py` (server): `/version` answers a commit of 7 or more hex characters in a git checkout.
- On a running world (port 8774, a small world: half the size, half the creatures): jump in, follow a creature, the
  address shows `#live?v=…&world=…&follow=…`; open its species: `#species?…&species=…`; open that address in a new tab:
  the same world, species card and creature open. A screenshot to the owner; the world stopped, the pane closed.

## Done means

- The tests fail before the change and pass after it; every test file passes; the check on a running world; pushed
  after the owner's yes.
