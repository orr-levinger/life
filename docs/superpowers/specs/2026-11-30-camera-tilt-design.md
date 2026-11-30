# Camera tilt in Live: design

## Goal (the owner's words, 2026-11-30)

"Can we have some scroll knob that I can get up and down, where if I take it all the way up, it's fully 90 degrees
from Earth, and full down, it's like I can be walking on the Earth ... I would like to be able like to walk on the
Earth and to just watch it from above, but from an angle."

## What the owner gets

A **Tilt** slider beside Live's zoom buttons, 0° to 90°:

- **90° (top):** straight down at the ground, exactly as Live looks today.
- **In between:** the same spot on the ground seen from an angle, the camera leaning back as it tilts, like a drone.
- **0° (bottom):** the camera at creature height on the ground, looking along the surface, as if walking among them.

The mouse still turns the planet and the wheel and the +/− buttons still zoom; the zoom sets how high the camera is,
the tilt sets the angle it looks at the ground from. Following a creature keeps it in the middle at any tilt. The
"from its eyes" view of a followed creature stays as it is.

## How it works (src/static/planet.js, src/viewer.html)

- Today the orbit controls move the camera round the planet's centre, always looking at the centre. They keep doing
  that, on a hidden **rig** camera. The camera that draws is placed from the rig each frame: the ground point under the
  rig (or the followed creature), the rig's height above the ground, and the tilt: at 90° it is the rig itself; lower, it
  swings back over the ground point toward the bottom of the screen, staying at the same distance, and looks at the
  ground point; at 0° it sits at creature height (above the ground by a small eye height) looking along the ground at
  the point.
- Picking a creature and placing one on the ground cast their rays from the drawing camera, so they hit what is seen.
- One pure function places the eye: `tiltedEye(ground, back, height, tilt, eyeHeight)` → eye position and the point it
  looks at.

## Out of scope

Walking with the keyboard; the "from its eyes" view; saving the tilt between visits.

## How it is checked

- A node test of `tiltedEye`: at 90° the eye is straight above the ground point at the height; at 0° it is at eye height
  above the ground; between, the eye's angle above the ground equals the tilt.
- Page tests: the slider (0-90, starting at 90) sends its value to the planet.
- In the browser pane: screenshots at 90°, 45° and 0°; clicking a creature at 45° picks it.

## Done means

The slider tilts the view from straight down to ground level; clicks still pick what is seen; tests pass; pushed.
