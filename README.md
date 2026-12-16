# particle_explosion

Hand-synced 3D particle explosion. A blue particle ball detonates when you
open your palm, then the exploded embers **gather back together in step with
your fingers** — half-closed palm, half-size ball.

Rendered with PyOpenGL against a black background in a cyberpunk blue/cyan
palette, with a faint cyan floor grid to sell the 3D depth.

## How the hand sync works

The tracking layer produces a **continuous openness value (0..1)** rather
than the usual coarse `fist` / `open` label. It is derived from the ratio of
average fingertip distance to average MCP-joint distance, which is scale
invariant, and then run through a frame-rate independent exponential
smoother.

That value drives two things simultaneously:

| your hand | openness | effect |
|---|---|---|
| flat palm | `1.00` | widest ball — this is the detonate pose |
| half closed | `~0.50` | ball shrinks to **exactly half** its size |
| closed fist | `0.00` | tight, dense core |

Every particle remembers a rest offset from the ball centre, and while the
cloud is exploded a **spring holds it under tension toward that rest
position**. The spring's strength is `1 - openness`, so an open hand lets the
cloud hang loose and closing your fingers draws it back in — smoothly, at
every intermediate pose, and always toward wherever your palm currently is.

It is tuned to feel physical rather than mechanical:

- the spring is slightly **under-damped** (`zeta ~= 0.90`), so embers
  overshoot a touch and settle instead of arriving dead-straight;
- each particle has a random **stagger threshold**, so the cloud collapses in
  a cascade rather than snapping rigid;
- **turbulence** jitters loose embers and fades out as the hand closes;
- embers **re-ignite** as they gather, so they visibly come back to life.

Closing the fist is no longer a trigger — the cloud re-arms itself once it has
finished gathering. A fist is only a fallback for when the embers have
already cooled away.

## Run it

```bash
./setup.sh          # first time only: creates venv + downloads the model
./run.sh            # camera 0, 1280x720
./run.sh --camera 1
```

| key | action |
|---|---|
| `SPACE` | detonate manually |
| `R` | reset the ball |
| `F1` | toggle the HUD |
| `S` | save a screenshot to `screenshots/` |
| `Q` / `ESC` | quit |

## Tests

```bash
PYTHONPATH=. venv/bin/python tools/test_sync.py        # physics, headless, <1s
PYTHONPATH=. venv/bin/python tools/test_integration.py # real GL + state machine
PYTHONPATH=. venv/bin/python tools/shoot.py            # render poses to shots/
```

`test_sync.py` sweeps the openness range and asserts the cloud settles onto a
correctly-scaled sphere at every level, that a real 0.45 s fist closes
produces a smooth gather with no single-frame snap, and that a half-closed
pose is stable with no creep.

`test_integration.py` drives the actual app with a scripted hand (only the
webcam is stubbed) and checks the full loop: detonate → gather → re-arm →
detonate again.
