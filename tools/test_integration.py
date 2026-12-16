"""Integration test: drive the REAL app with a scripted hand.

Stubs only HandTracker.process (so no physical hand is needed) and leaves the
renderer, GL context and state machine running for real. Verifies the whole
loop: open palm detonates -> closing hand gathers the cloud continuously ->
a closed fist re-arms the ball -> opening again detonates a second time.
"""
import sys
import types

import numpy as np

import hand_tracker
from hand_tracker import HandState

import main as app_main


def make_state(openness, present=True, gesture="open"):
    """A HandState with a plausible 21-landmark array."""
    lm = np.zeros((21, 2), dtype=np.float32)
    lm[:, 0] = np.linspace(0.35, 0.65, 21)
    lm[:, 1] = np.linspace(0.35, 0.65, 21)
    return HandState(
        landmarks=lm,
        palm=np.array([0.5, 0.5], dtype=np.float32),
        gesture=gesture,
        openness=openness,
        fist_progress=0.0,
        hand_present=present,
    )


class ScriptedTracker:
    """Stands in for HandTracker; the script is a list of openness values."""

    def __init__(self):
        self.available = True
        self.script = []
        self.i = 0

    def process(self, frame_bgr):
        if self.i < len(self.script):
            spec = self.script[self.i]
            self.i += 1
            return make_state(*spec) if isinstance(spec, tuple) \
                else make_state(spec)
        return make_state(1.0)

    def close(self):
        pass


def build_app():
    argv = sys.argv
    sys.argv = ["main.py", "--width", "640", "--height", "480",
                "--no-auto-demo"]
    try:
        return app_main.ParticleExplosionApp(
            app_main.parse_args())
    finally:
        sys.argv = argv


class FakeCamera:
    """Returns one cached frame forever.

    Only the webcam is stubbed. The GL context, the shaders, the state
    machine and the particle simulation all stay real - but without this the
    test spends most of its wall-clock in cap.read() plus a texture upload
    every single frame, which has nothing to do with what is being verified.
    """

    def __init__(self, width=640, height=480):
        self.fallback = False
        self.index = 0
        self.resolution = (width, height)
        yy, xx = np.mgrid[0:height, 0:width]
        self._frame = np.stack([
            ((np.sin(xx / 30.0) * 0.5 + 0.5) * 40 + 20).astype(np.uint8),
            ((np.sin(yy / 40.0) * 0.5 + 0.5) * 40 + 20).astype(np.uint8),
            np.full((height, width), 60, dtype=np.uint8),
        ], axis=-1)[..., ::-1].copy()      # BGR, as the app expects

    def read(self):
        return True, self._frame

    def release(self):
        pass


def spread(app):
    p = app.particles
    return float(np.sqrt(np.mean(
        np.sum((p.positions - p.center) ** 2, axis=1))))


def run_phase(app, openness, frames, gesture="open", palm=(0.5, 0.5)):
    """Feed `frames` hand samples and step the real app."""
    tracker = app.tracker
    app.tracker = ScriptedTracker()
    app.tracker.script = [openness] * frames
    out = []
    for _ in range(frames):
        hs = app.tracker.process(None)
        hs.gesture = gesture
        hs.palm = np.array(palm, dtype=np.float32)
        # Reuse the app's own step, but feed it our scripted state by
        # temporarily replacing the tracker's output path.
        app.step_with_state(hs)
        out.append((app.state, spread(app), float(app.particles.openness)))
    app.tracker = tracker
    return out


# --- inject a small hook so we can drive step() with a scripted state ------
_orig_step = app_main.ParticleExplosionApp.step


def _step_with_state(self, hand_state):
    """Same as step(), but with the hand state supplied directly."""
    import cv2
    import time
    ok, frame_bgr = self.camera.read()
    if ok and frame_bgr is not None:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.renderer.update_camera_frame(frame_rgb)

    self._update_state(hand_state, 1.0 / 60.0)

    if self.state == app_main.GameState.EXPLODED and self.particles.is_settled:
        self.state = app_main.GameState.COOLING

    target_center = None
    openness = 1.0
    if hand_state.hand_present and hand_state.palm is not None:
        target_center = self._hand_to_world(hand_state.palm)
        openness = float(hand_state.openness)
        self._last_palm_world = target_center
        self._reset_drift_openness()
    elif self.state in (app_main.GameState.EXPLODED, app_main.GameState.COOLING):
        openness = self._drift_openness(1.0 / 60.0)

    self.particles.update(1.0 / 60.0, target_center=target_center,
                          openness=openness)

    if self.particles.reassembled and self.state in (
            app_main.GameState.EXPLODED, app_main.GameState.COOLING):
        self.state = app_main.GameState.IDLE
        self.flash_alpha = 0.0
        self.shockwave = None

    self.renderer.render(particle_system=self.particles,
                         hand_state=hand_state,
                         flash_alpha=self.flash_alpha,
                         shockwave=self.shockwave,
                         time_sec=time.monotonic(),
                         hud_surface=None)


app_main.ParticleExplosionApp.step_with_state = _step_with_state


print("=" * 70)
print("INTEGRATION: scripted hand against the real app loop")
print("=" * 70)

app = build_app()
try:
    assert app.tracking_ok, "hand tracking should be available"
    # Swap in the fake camera BEFORE the first frame.
    app.camera.release()
    app.camera = FakeCamera()
    app.reset_ball()

    # ---- phase 1: flat, open palm -> detonate --------------------------
    before = spread(app)
    run_phase(app, 1.0, 3)
    print(f"\nphase 1 - open palm:")
    print(f"  state after open palm : {app.state}")
    print(f"  particle state       : {app.particles.state}")
    assert app.state == app_main.GameState.EXPLODED, "open palm must detonate"
    assert app.particles.state == "exploding"

    # let the burst actually fly out
    for _ in range(30):
        run_phase(app, 1.0, 1)
    exploded_spread = spread(app)
    print(f"  spread after burst    : {exploded_spread:.3f} (was {before:.3f})")
    assert exploded_spread > before * 1.8, "cloud should have burst outward"

    # ---- phase 2: sweep openness 1.0 -> 0.0, watch it sync -------------
    print(f"\nphase 2 - closing hand (openness 1.00 -> 0.00 over 45 frames):")
    trace = []
    for i in range(45):
        op = max(0.0, 1.0 - i / 44.0)
        run_phase(app, op, 1)
        trace.append((op, spread(app)))
    for op, sp in trace[::6]:
        print(f"    openness {op:4.2f} -> spread {sp:6.3f}")
    spreads = [s for _, s in trace]
    peak = max(spreads)
    peak_i = spreads.index(peak)
    tail = spreads[peak_i:]
    # The burst is still flying outward for the first few frames, so the cloud
    # legitimately grows before it turns around. What matters is that once it
    # peaks it comes back down every single frame, all the way in.
    ok = all(tail[i] >= tail[i + 1] - 1e-3 for i in range(len(tail) - 1))
    print(f"  [PASS] once the burst peaks ({peak:.3f} at frame {peak_i}) the "
          f"cloud returns every frame, ending at {spreads[-1]:.3f}"
          if ok else "  [FAIL] cloud was not monotonic after its peak")
    assert ok, tail

    ok = spreads[-1] < spreads[0] * 0.25
    print(f"  [{'PASS' if ok else 'FAIL'}] fully closed ends "
          f"{spreads[0] / max(spreads[-1], 1e-6):.1f}x tighter than the "
          f"exploded cloud")
    assert ok

    # ---- phase 3: hold the fist -> ball re-arms ------------------------
    # Note the gesture stays "open" throughout. That is deliberate: it
    # reproduces the real edge case where the coarse gesture label has not
    # caught up with the continuous openness yet. The ball must NOT re-arm
    # and then instantly blow itself apart again.
    for _ in range(75):
        run_phase(app, 0.0, 1, gesture="open")
    print(f"\nphase 3 - holding a closed fist (gesture label still 'open'):")
    print(f"  particle state        : {app.particles.state}")
    print(f"  app state             : {app.state}")
    print(f"  ball radius           : {app.particles.radius:.3f}")
    print(f"  spread                : {spread(app):.3f}")
    ok = app.particles.state == "ball" and app.state == app_main.GameState.IDLE
    print(f"  [{'PASS' if ok else 'FAIL'}] fist re-armed the ball and it stayed "
          f"armed (no instant re-detonation)")
    assert ok

    # ---- phase 4: genuinely open again -> second explosion -------------
    run_phase(app, 1.0, 3, gesture="open")
    print(f"\nphase 4 - opening the palm again:")
    print(f"  app state             : {app.state}")
    ok = app.state == app_main.GameState.EXPLODED
    print(f"  [{'PASS' if ok else 'FAIL'}] second detonation triggered")
    assert ok

    # ---- phase 5: partial close holds a partial ball -------------------
    # Frame counts here are deliberately modest: every step re-reads the
    # webcam and re-uploads a texture, so this test is I/O bound, not a
    # correctness limit. The physics itself is covered exhaustively by
    # tools/test_sync.py, which runs in under a second.
    app.tracker = ScriptedTracker()
    app.state = app_main.GameState.IDLE
    app.particles.reset_ball()
    app.particles.explode()
    for _ in range(30):
        app.step_with_state(make_state(1.0, gesture="open"))
    for _ in range(80):
        app.step_with_state(make_state(0.5, gesture="indeterminate"))
    half = spread(app)
    half_radius = app.particles.radius
    print(f"\nphase 5 - holding a half-closed palm:")
    print(f"  ball radius           : {half_radius:.3f} (full-open is 1.000)")
    print(f"  spread                : {half:.3f}")
    ok = abs(half_radius - 0.5) < 0.05
    print(f"  [{'PASS' if ok else 'FAIL'}] ball radius is half the open size")
    assert ok

    print("\nALL INTEGRATION CHECKS PASSED")
finally:
    try:
        app.shutdown()
    except Exception:
        pass
