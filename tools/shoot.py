"""Render real frames to PNG so the look can be inspected.

Drives the real app (real GL context, real shaders) through the key poses and
saves one screenshot per pose using the app's own glReadPixels path.
"""
import sys

import numpy as np

import main as app_main
from hand_tracker import HandState

sys.path.insert(0, ".")


def make_state(openness, gesture="open", palm=(0.5, 0.5)):
    lm = np.zeros((21, 2), dtype=np.float32)
    lm[:, 0] = np.linspace(0.36, 0.64, 21)
    lm[:, 1] = np.linspace(0.36, 0.64, 21)
    return HandState(landmarks=lm,
                     palm=np.array(palm, dtype=np.float32),
                     gesture=gesture,
                     openness=openness,
                     fist_progress=0.0,
                     hand_present=True)


import cv2
import time
from OpenGL.GL import glFinish, glReadPixels, GL_RGB, GL_UNSIGNED_BYTE


def save(app, name):
    glFinish()
    data = glReadPixels(0, 0, app.width, app.height, GL_RGB, GL_UNSIGNED_BYTE)
    arr = np.frombuffer(data, dtype=np.uint8).reshape((app.height, app.width, 3))
    arr = np.flipud(arr)                      # GL is bottom-up
    path = f"shots/{name}.png"
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    # Report the actual pixel statistics so the palette can be verified
    # numerically rather than by eye.
    b = arr[..., 0].astype(np.int32)
    g = arr[..., 1].astype(np.int32)
    r = arr[..., 2].astype(np.int32)
    px = arr.reshape(-1, 3).astype(np.float32)
    bg_corner = px[:200, :200].mean(axis=0)
    print(f"  {name:22s} corner(bgr)=({bg_corner[0]:5.1f},{bg_corner[1]:5.1f},"
          f"{bg_corner[2]:5.1f})  blue-dominant px={100*np.mean(b > r + 12):5.1f}%"
          f"  max={px.max(axis=0).astype(int)}")


def step(app, hs):
    """One frame with a scripted hand state (mirrors app.step())."""
    app._update_state(hs, 1.0 / 60.0)
    if app.state == app_main.GameState.EXPLODED and app.particles.is_settled:
        app.state = app_main.GameState.COOLING

    tc = None
    op = 1.0
    if hs.hand_present and hs.palm is not None:
        tc = app._hand_to_world(hs.palm)
        op = float(hs.openness)
        app._last_palm_world = tc
        app._reset_drift_openness()
    app.particles.update(1.0 / 60.0, target_center=tc, openness=op)

    if app.particles.reassembled and app.state in (
            app_main.GameState.EXPLODED, app_main.GameState.COOLING):
        app.state = app_main.GameState.IDLE
        app.flash_alpha = 0.0
        app.shockwave = None

    if app.flash_alpha > 0.0:
        app.flash_alpha = max(0.0, app.flash_alpha - (1.0 / 60.0) * 4.2)
    if app.shockwave is not None:
        app.shockwave["radius"] += (1.0 / 60.0) * 600.0
        app.shockwave["alpha"] = max(0.0, app.shockwave["alpha"] - (1.0 / 60.0) * 1.4)
        if app.shockwave["alpha"] <= 0.01:
            app.shockwave = None

    app.renderer.render(particle_system=app.particles,
                        hand_state=hs,
                        flash_alpha=app.flash_alpha,
                        shockwave=app.shockwave,
                        time_sec=time.monotonic(),
                        hud_surface=None)


argv = sys.argv
sys.argv = ["main.py", "--width", "900", "--height", "640", "--no-auto-demo"]
app = app_main.ParticleExplosionApp(app_main.parse_args())
sys.argv = argv

try:
    app.shot_dir.mkdir(parents=True, exist_ok=True)
    import os
    os.makedirs("shots", exist_ok=True)

    print("rendering poses -> shots/")

    # 1. idle assembled ball at full open.
    #    Gesture must NOT be "open" here or it detonates on frame 1.
    app.reset_ball()
    for _ in range(30):
        step(app, make_state(1.0, gesture="indeterminate"))
    save(app, "1_ball_open")

    # 2. just detonated
    app._trigger_explosion(make_state(1.0))
    for _ in range(2):
        step(app, make_state(1.0))
    save(app, "2_explosion")

    # 3. burst at full spread
    for _ in range(30):
        step(app, make_state(1.0))
    save(app, "3_burst_spread")

    # 4. half-closed - the money shot: cloud gathered to ~half
    for i in range(45):
        step(app, make_state(max(0.0, 1.0 - i / 44.0)))
    for _ in range(30):
        step(app, make_state(0.5))
    save(app, "4_half_closed")

    # 5. fully closed - tight core
    for _ in range(90):
        step(app, make_state(0.0, gesture="fist"))
    save(app, "5_fist_core")

    print("\nDone.")
finally:
    try:
        app.shutdown()
    except Exception:
        pass
