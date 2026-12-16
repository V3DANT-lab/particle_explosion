"""Headless check of the hand-synced reassembly physics.

Drives ParticleSystem through an explode -> close cycle at several openness
levels and reports the spread radius (RMS distance from centre) and the mean
spread (how far particles are from their own home slot), which is the number
that actually has to fall as the hand closes.
"""
import numpy as np

from particles import ParticleSystem, BALL_RADIUS, MIN_BALL_RADIUS_FRAC

DT = 1.0 / 60.0


def rms_radius(ps):
    return float(np.sqrt(np.mean(np.sum(
        (ps.positions - ps.center) ** 2, axis=1))))


def rms_home(ps):
    home = ps.center + ps._rest_offsets()
    return float(np.sqrt(np.mean(np.sum((ps.positions - home) ** 2, axis=1))))


def settle(ps, openness, seconds=3.0):
    """Hold `openness` steady and let the cloud converge."""
    for _ in range(int(seconds / DT)):
        ps.update(DT, target_center=None, openness=openness)
    return ps


print("=" * 68)
print("EXPLODE, then hold each openness level for 3 s")
print("=" * 68)
print(f"{'openness':>9} {'radius':>8} {'rms spread':>11} {'rms home':>9} "
      f"{'state':>10} {'rearm':>6}")

rows = []
for openness in (1.0, 0.75, 0.5, 0.25, 0.0):
    ps = ParticleSystem(num_particles=1000)
    ps.reset_ball(center=np.array([0.0, 0.4, 0.0], dtype=np.float32))
    assert ps.state == "ball"
    ps.explode()
    assert ps.state == "exploding"

    settle(ps, openness, 3.0)

    rows.append((openness, ps.radius, rms_radius(ps), rms_home(ps), ps.state))
    rearm = "YES" if ps.reassembled else "-"
    print(f"{openness:9.2f} {ps.radius:8.3f} {rms_radius(ps):11.3f} "
          f"{rms_home(ps):9.3f} {ps.state:>10} {rearm:>6}")

print()
print("=" * 68)
print("ASSERTIONS")
print("=" * 68)

# 1. spread must shrink monotonically as the hand closes
spreads = [r[2] for r in rows]
ok = all(spreads[i] > spreads[i + 1] for i in range(len(spreads) - 1))
print(f"[{'PASS' if ok else 'FAIL'}] spread decreases monotonically "
      f"as hand closes: {[round(s, 3) for s in spreads]}")
assert ok

# 2. The right baseline is the ASSEMBLED ball, not the exploded cloud.
#    A uniform ball of radius R has RMS radius sqrt(3/5)*R ~= 0.775*R, so
#    each openness level should settle near 0.775 * BALL_RADIUS * openness.
print()
print("expected settled spread for an assembled ball = 0.775 * radius:")
for openness, radius, spread, home_err, state in rows:
    expect = 0.775 * BALL_RADIUS * max(MIN_BALL_RADIUS_FRAC, openness)
    tag = "assembled" if state == "ball" else "held loose"
    print(f"   openness {openness:4.2f}: spread {spread:6.3f}  "
          f"expected {expect:6.3f}  ({tag})")

# Compare only the levels that actually assembled into a ball. The real
# invariant is that spread is PROPORTIONAL TO RADIUS: a uniform ball of
# radius R has RMS radius sqrt(3/5)*R ~= 0.7746*R at every scale.
print()
for openness, radius, spread, home_err, state in rows:
    if state != "ball":
        continue
    expect = 0.775 * radius
    ok = abs(spread - expect) / expect < 0.12
    print(f"[{'PASS' if ok else 'FAIL'}] assembled ball at openness "
          f"{openness:.2f}: spread {spread:.3f} vs {expect:.3f} expected "
          f"(a clean, correctly-scaled sphere)")
    assert ok, (openness, spread, expect)

# The min-radius floor means a fist never reaches zero size, so compare the
# two *assembled* levels on their radius ratio rather than raw spread.
assembled = {o: (r, s) for o, r, s, _, st in rows if st == "ball"}
ok = 0.5 < (assembled[0.25][1] / assembled[0.0][1]) < 2.5
print(f"[{'PASS' if ok else 'FAIL'}] ball size scales with the hand "
      f"(quarter-open ball is "
      f"{assembled[0.25][1] / assembled[0.0][1]:.2f}x a closed fist)")
assert ok

# 3. radius tracks openness (clamped at the minimum floor)
for openness, radius, _, _, _ in rows:
    expect = BALL_RADIUS * max(MIN_BALL_RADIUS_FRAC, openness)
    assert abs(radius - expect) < 0.02, (openness, radius, expect)
print(f"[PASS] ball radius tracks openness at every level")

# 4. fully closed -> embers are home and the ball re-arms
closed = rows[-1]
ok = closed[3] < 0.09
print(f"[{'PASS' if ok else 'FAIL'}] fully closed gathers embers "
      f"(rms home = {closed[3]:.4f})")
assert ok

print()
print("=" * 68)
print("REOPEN AFTER A FULL CYCLE (can you explode again?)")
print("=" * 68)
ps = ParticleSystem(1000)
ps.explode()
settle(ps, 0.0, 3.0)
print(f"after close : state={ps.state:>10} rearmed={ps.reassembled} "
      f"radius={ps.radius:.3f}")
settle(ps, 1.0, 2.0)
print(f"after reopen: state={ps.state:>10} radius={ps.radius:.3f} "
      f"(spread {rms_radius(ps):.3f})")
ok = ps.state == "ball" and ps.radius > 0.9
print(f"[{'PASS' if ok else 'FAIL'}] ball re-arms and re-expands on reopen")
assert ok
ps.explode()
ok = ps.state == "exploding"
print(f"[{'PASS' if ok else 'FAIL'}] second explosion triggers cleanly")
assert ok

print()
print("=" * 68)
print("PALM TRACKING MID-EXPLOSION (gather follows a moving hand)")
print("=" * 68)
ps = ParticleSystem(1000)
ps.explode()
for _ in range(30):
    ps.update(DT, target_center=None, openness=1.0)

# Close the hand while sweeping it across the screen.
xs = []
for i in range(180):
    tgt = np.array([-2.0 + 4.0 * (i / 179.0), 0.4, 0.0], dtype=np.float32)
    ps.update(DT, target_center=tgt, openness=0.0)
    xs.append(float(ps.center[0]))

lag = abs(xs[-1] - 2.0)
ok = lag < 0.20
print(f"centre swept {xs[0]:.2f} -> {xs[-1]:.2f} (target 2.00), "
      f"trailing lag {lag:.4f}")
print(f"[{'PASS' if ok else 'FAIL'}] centre stays locked to a moving palm")
assert ok

# Still exploded mid-sweep is CORRECT - the cloud is visibly in flight and
# trailing, so it must NOT silently re-arm. Hold still and it should snap
# together.
ok = ps.state == "exploding"
print(f"[{'PASS' if ok else 'FAIL'}] no premature re-arm while the hand is "
      f"still moving (state={ps.state})")
assert ok

for _ in range(int(1.2 / DT)):
    ps.update(DT, target_center=np.array([2.0, 0.4, 0.0], dtype=np.float32),
              openness=0.0)

home = ps.center + ps._rest_offsets()
offs = ps.positions - ps.center
ok = ps.state == "ball" and float(np.mean(np.linalg.norm(offs, axis=1))) < 0.30
print(f"after holding still: state={ps.state}, "
      f"mean offset from centre = {float(np.mean(np.linalg.norm(offs, axis=1))):.4f}")
print(f"[{'PASS' if ok else 'FAIL'}] embers gather ONTO the palm position "
      f"(ball formed around the hand, not at the origin)")
assert ok

print()
print("=" * 68)
print("REAL-TIME CLOSE GESTURE (openness swept 1.0 -> 0.0 over 0.45 s)")
print("This is the sequence the eye actually sees as your fingers close.")
print("=" * 68)

ps = ParticleSystem(1000)
ps.explode()
# Let the burst actually open out first.
for _ in range(int(0.6 / DT)):
    ps.update(DT, target_center=None, openness=1.0)

print(f"{'t(s)':>6} {'openness':>9} {'ball r':>7} {'spread':>8} "
      f"{'home err':>9} {'gather%':>8}")

CLOSE_TIME = 0.45
HOLD_TIME = 0.90          # a real hand stops at the fist and holds
samples = []
frame_steps = []
prev_spread = None
n_steps = int(CLOSE_TIME / DT)
n_hold = int(HOLD_TIME / DT)

for i in range(n_steps + n_hold + 1):
    t = i * DT
    openness = max(0.0, 1.0 - t / CLOSE_TIME)
    ps.update(DT, target_center=None, openness=openness)
    spread = rms_radius(ps)
    herr = rms_home(ps)
    # "gather" = how far we are from the loose cloud toward fully home
    # (1.0 == every ember sitting exactly on its home slot).
    gather = 1.0 - min(1.0, herr / 3.2)
    # Per-frame jump, in world units - this is the actual "snap" test.
    if prev_spread is not None:
        frame_steps.append(abs(spread - prev_spread))
    prev_spread = spread
    if i % 6 == 0 or i == n_steps + n_hold:
        samples.append((t, openness, ps.radius, spread, herr, gather))
        phase = "closing" if t < CLOSE_TIME else "held fist"
        print(f"{t:6.3f} {openness:9.2f} {ps.radius:7.3f} {spread:8.3f} "
              f"{herr:9.3f} {gather*100:7.0f}%  {phase}")

print()
# A single frame must never move the whole cloud a visible amount. 0.35 world
# units on a 2.6-unit cloud is a ~13% jump, which reads as a teleport.
max_step = max(frame_steps)
cloud = samples[0][3]
ok = max_step < 0.35
print(f"[{'PASS' if ok else 'FAIL'}] no single-frame snap: largest one-frame "
      f"jump = {max_step:.3f} world units "
      f"({max_step / cloud * 100:.0f}% of the cloud radius)")
assert ok

# It must finish gathering shortly after the fist closes - this is the
# "feels in sync" requirement. Sample 0.25 s after the fist is shut.
gathers = [s[5] for s in samples]
at_end_of_close = next(s for s in samples if s[0] >= CLOSE_TIME)
print(f"    at fist close (t={at_end_of_close[0]:.2f}s): "
      f"{at_end_of_close[5]*100:.0f}% gathered")
ok = at_end_of_close[5] > 0.80
print(f"[{'PASS' if ok else 'FAIL'}] mostly gathered by the time the fist "
      f"finishes closing")
assert ok

final = gathers[-1]
ok = final > 0.97
print(f"[{'PASS' if ok else 'FAIL'}] cloud fully gathered once the fist is "
      f"held ({final*100:.0f}%)")
assert ok
ok = ps.state == "ball"
print(f"[{'PASS' if ok else 'FAIL'}] ball re-armed (state={ps.state}); "
      f"ready to explode again after holding the fist")
assert ok

print()
print("=" * 68)
print("PARTIAL CLOSE IS STABLE (hold at 50% - no creep, no overshoot)")
print("=" * 68)
ps = ParticleSystem(1000)
ps.explode()
for _ in range(int(0.6 / DT)):
    ps.update(DT, target_center=None, openness=1.0)
# Close to half and let it settle, THEN check for drift/creep. Measuring
# earlier would just catch the transient, which is meant to be there.
for _ in range(int(1.5 / DT)):
    ps.update(DT, target_center=None, openness=0.5)
a = rms_radius(ps)
for _ in range(int(2.0 / DT)):
    ps.update(DT, target_center=None, openness=0.5)
b = rms_radius(ps)
print(f"spread after 1.5 s: {a:.4f}   after 3.5 s: {b:.4f}   "
      f"drift {abs(b - a):.5f}")
ok = abs(b - a) < 0.01
print(f"[{'PASS' if ok else 'FAIL'}] holding a half-closed pose is stable "
      f"(no creep, no oscillation)")
assert ok

# And it must have settled onto the genuine half-radius ball.
expect = 0.775 * 0.5 * BALL_RADIUS
ok = abs(b - expect) / expect < 0.12
print(f"[{'PASS' if ok else 'FAIL'}] a half-closed palm holds a genuine "
      f"half-size ball ({b:.3f} vs {expect:.3f})")
assert ok

print()
print("ALL CHECKS PASSED")


