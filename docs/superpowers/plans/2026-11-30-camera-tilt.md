# Camera tilt in Live: plan

**Goal:** a Tilt slider in Live, 90° (straight down) to 0° (walking on the ground).

**Architecture:** the orbit controls drive a hidden rig camera; `steer` places the drawing camera from the rig, the
ground point (or the followed creature) and the tilt through `tiltedEye`; rays come from the drawing camera.

**Tech Stack:** three.js, the page's plain JavaScript; tests in Python (node for the pure function).

**Spec:** `docs/superpowers/specs/2026-11-30-camera-tilt-design.md`.

## Global Constraints

- 90° looks exactly as today. The world is untouched. One commit for the task.

## Review Focus

The drawing camera and the rays agree; the controls still turn and zoom.

### Task 1: The tilt

**Files:** `src/static/planet.js`, `src/viewer.html`. Tests: `tests/test_tilt.py` (new).

- [ ] Step 1: tests first: `tiltedEye` in node: tilt 90 → the eye straight above the ground point at the given height;
  tilt 0 → at eye height above the ground, looking along it; tilt 45 → the eye 45° above the ground seen from the
  point. The page has a range input `id="tilt"` (0-90, value 90) that calls `Planet.tilt(`; `planet.js` exports
  `tilt(` and casts rays from the drawing camera. Run `python -m unittest tests.test_tilt` → FAIL.
- [ ] Step 2: the change. Run `python -m unittest tests.test_tilt tests.test_viewer` → OK.
- [ ] Step 3: in the browser pane (a half-size world): screenshots at 90°, 45° and 0°; a click on a creature at 45°
  follows it.
- [ ] Step 4: commit "Tilt the camera in Live"; push `HEAD:evolve-from-scratch` and `HEAD:master` (fast-forwards), as
  the owner asked for the last change ("push it to main").

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The eye's place | `python -m unittest tests.test_tilt` | `OK` |
| 2 | The page | `python -m unittest tests.test_viewer` | `OK` |
| 3 | Seen | Step 3 screenshots | straight down, an angle, ground level; a click picks |
| 4 | Pushed | `git log origin/master -1` | the commit "Tilt the camera in Live" |
