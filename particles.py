"""
Particle system for the explosion demo.

Holds 1000 particles and provides:
  * reset_ball()      - arrange particles in a uniform-density sphere
  * update(dt, ...)   - advance the simulation one step
  * explode(center)   - kick off the explosion from a given 3D center
  * buffer accessors  - positions / colors / sizes / lives for the renderer

States:
  * "ball"      - particles arranged in a slowly rotating sphere
  * "exploding" - the embers burst apart and hang in the air, but they are
                  *always* under tension toward a home position. How tightly
                  they gather is driven by `close_amount` (see below), so the
                  cloud continuously mirrors how shut your hand is.
  * "settled"   - hand fully open, embers cooled to nothing; stays here
                  until reset_ball()

Hand-synced reassembly
----------------------
The old version exploded, faded the embers to nothing and then required a
*fully* closed fist to rebuild the ball. Half-closed did nothing at all.

Now every particle permanently remembers a *rest offset* from the ball
centre, and the ball radius itself is driven by how open your hand is:

    openness = 1.0  ->  radius = BALL_RADIUS   (flat palm, wide ball)
    openness = 0.5  ->  radius = BALL_RADIUS/2 (half-closed, tight ball)
    openness = 0.0  ->  radius = MIN_BALL_RADIUS (fist, dense core)

While exploding, a spring pulls each ember toward `centre + rest_offset`.
The spring is scaled by `close_amount = 1 - openness`, so an open hand lets
the cloud hang loose and closing your fingers gathers it back in - smoothly,
continuously, and always toward wherever your palm currently is, because the
centre keeps tracking the hand even mid-explosion.

To make that read as physical rather than mechanical:
  * the spring is slightly *under*-damped, so embers overshoot a touch and
    settle back instead of arriving dead-straight;
  * each particle carries a random "stagger" threshold, so the cloud
    collapses in a cascade rather than every ember snapping at once;
  * a turbulence term jitters loose embers and fades out as the hand closes,
    so the final gather is clean;
  * embers *re-ignite* (life climbs back to 1) while you are closing, so
    they visibly come back to life as they come together.

Units
-----
Positions, velocities and *radii* are in world units. The renderer turns a
radius into pixels with a proper perspective divide, so a particle's on
screen size shrinks as it moves away from the camera - that is what sells
the 3D depth. (`sizes` must therefore hold world-space radii, not pixels.)

All heavy lifting is done with NumPy so 1000 particles update in a single
vectorized pass per frame.
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Constants - tune these to taste
# ---------------------------------------------------------------------------
NUM_PARTICLES       = 1000
BALL_RADIUS         = 1.0          # world units, at a fully open palm

# A fully closed fist must NOT collapse the ball to a mathematical point:
# coincident particles produce degenerate normals and a re-explosion from a
# zero-radius core looks wrong. This floor keeps a small, dense core.
MIN_BALL_RADIUS_FRAC = 0.14        # fraction of BALL_RADIUS at openness 0

# The embers do NOT fall: there is no gravity and no floor collision.
GRAVITY             = 0.0          # deliberately zero - embers float
AIR_DRAG            = 1.8          # per second; bleeds off the burst
                                   # velocity within ~1s so the cloud
                                   # separates and then stops, hanging
                                   # in the air
BOUND_DAMPING       = 0.45         # energy retained when a particle is
                                   # turned back by a soft boundary
EXPLOSION_SPEED_MIN = 3.4
EXPLOSION_SPEED_MAX = 6.6
LIFE_DECAY_PER_SEC  = 0.26         # how fast a particle cools off
ROTATION_SPEED      = 0.45         # rad/s, slow spin while in ball state

# ---- Reassembly spring ----------------------------------------------------
# omega^2 = RETURN_SPRING -> omega ~= 16 rad/s. This value was picked by
# measuring the real gesture (openness swept 1 -> 0 over 0.45 s): weaker
# springs left the cloud still visibly drifting outward a quarter of a second
# after the fingers had shut, which reads as "not connected to my hand".
# This settles the embers in ~0.35 s while keeping the largest single-frame
# step under ~6% of the cloud radius, so it never looks like a snap.
RETURN_SPRING       = 260.0
# Critical damping for that omega would be 2*omega ~= 32.3. Sitting at 29
# (zeta ~= 0.90) keeps a small, visible overshoot so the embers arrive with
# a little spring instead of dead-stopping.
RETURN_DAMPING      = 29.0

# Random per-particle jitter applied only while the cloud is loose. Fades to
# zero as the hand closes so the assembled ball is clean.
TURBULENCE          = 1.2

# Each particle gets a random threshold in [0, STAGGER_MAX]. A particle only
# starts springing home once close_amount exceeds its own threshold, which
# turns a single rigid snap into an organic cascade. Kept modest so the
# stragglers still arrive within the settle time.
STAGGER_MAX         = 0.28

# Embers re-ignite as the hand closes instead of fading out for good.
LIFE_REGEN_PER_SEC  = 1.9

# Re-arm thresholds: the ball counts as rebuilt once the hand is at least
# this closed AND the cloud is this close to its home shape. The distance
# tolerance is a FRACTION OF THE CURRENT RADIUS, not an absolute distance -
# an absolute one is far too loose for a small ball (a 0.2-unit error on a
# 0.25-radius ball would be adopted as the new rest shape and leave the
# reassembled ball permanently lumpy and oversized).
REARM_CLOSE         = 0.60
REARM_DIST_FRAC     = 0.15
REARM_DIST_MIN      = 0.012

# How fast the ball centre chases the palm. This runs even while exploded so
# the embers always gather toward wherever your hand actually is. It is a
# little quicker than a plain lerp so the cloud stays visually locked to the
# palm instead of trailing a quarter-ball behind a fast sweep.
CENTER_FOLLOW      = 9.0

# How fast the ball radius chases the hand-derived target.
RADIUS_FOLLOW       = 4.5

FLOOR_Y             = -4.2         # height of the reference floor grid.
                                   # Purely a visual depth cue - it sits
                                   # well below the cloud, which never
                                   # drops below about y = -3.6

# Soft world bounds. They keep the drifting cloud inside the view and, more
# importantly, keep it in front of the camera (which sits at z = +5, so the
# +z limit is much tighter than the others). These are generous enough that
# the burst normally stops before it ever reaches them.
BOUND_X = 5.0
BOUND_Y_MIN, BOUND_Y_MAX = -3.6, 4.2
BOUND_Z_MIN, BOUND_Z_MAX = -5.0, 2.6

# A sphere filled with uniform volume density has E[r^2] = 3/5, i.e. an RMS
# radius of sqrt(3/5) ~= 0.7746 at radius 1. Reassembly normalises the shape
# it adopts back to this value so a rebuilt ball always has the same density
# profile as a freshly-generated one, at any scale.
UNIT_BALL_RMS = math.sqrt(3.0 / 5.0)

# Particle radius range, in world units. With a 60 deg vertical FOV and a
# 720px-tall viewport, a radius of 0.03 is roughly 3px across at the
# camera's default distance - i.e. a small glowing ember.
PARTICLE_RADIUS_MIN = 0.020
PARTICLE_RADIUS_MAX = 0.065


class ParticleSystem:
    """Vectorized particle simulation backed by NumPy."""

    def __init__(self, num_particles: int = NUM_PARTICLES) -> None:
        self.n = num_particles

        # Per-particle arrays
        self.positions  = np.zeros((self.n, 3), dtype=np.float32)
        self.velocities = np.zeros((self.n, 3), dtype=np.float32)
        self.colors     = np.zeros((self.n, 3), dtype=np.float32)
        self.sizes      = np.zeros((self.n, 1), dtype=np.float32)
        self.lives      = np.ones(self.n, dtype=np.float32)

        # Rest offsets inside a UNIT ball (radius 1). The world-space rest
        # position is always `centre + offset * self.radius`, which is what
        # lets the target shape shrink and grow with the hand.
        self._base_positions = np.zeros((self.n, 3), dtype=np.float32)

        # Untinted palette; `colors` is derived from it each frame so the
        # heat/cool cycle never accumulates rounding drift.
        self._base_colors = np.zeros((self.n, 3), dtype=np.float32)

        # Random phase so the flicker is uncorrelated between particles.
        self._phase = np.zeros(self.n, dtype=np.float32)

        # Per-particle reassembly stagger threshold, in [0, STAGGER_MAX].
        self._stagger = np.zeros(self.n, dtype=np.float32)

        self.center = np.array([0.0, 0.4, 0.0], dtype=np.float32)
        self.time   = 0.0
        self.state   = "ball"

        # Live ball radius in world units, chased towards the hand.
        self.radius = BALL_RADIUS

        # Smoothed hand openness (0 = fist .. 1 = flat palm). main.py feeds
        # this in every frame; it is smoothed again here so the radius and
        # the spring force both move on a silkier curve than the raw signal.
        self._openness = 1.0
        self._openness_target = 1.0

        # Set for exactly one frame when the cloud finishes gathering, so the
        # state machine in main.py can re-arm without polling geometry.
        self.reassembled = False

        self.reset_ball()

    # ------------------------------------------------------------------ setup
    def reset_ball(self, center=None) -> None:
        """Arrange the particles in a uniformly-filled sphere."""
        if center is not None:
            self.center = np.asarray(center, dtype=np.float32)

        n = self.n

        # Uniform sampling inside a *unit* ball: r = cbrt(u) gives constant
        # volume density, and a uniform cosine for the polar angle. The real
        # world radius is applied later by _rest_offsets().
        u = np.random.rand(n)
        r = np.cbrt(u).astype(np.float32)

        cos_theta = (1.0 - 2.0 * np.random.rand(n)).astype(np.float32)
        cos_theta = np.clip(cos_theta, -0.999, 0.999)
        sin_theta = np.sqrt(1.0 - cos_theta ** 2).astype(np.float32)
        phi = (2.0 * np.pi * np.random.rand(n)).astype(np.float32)

        x = (r * sin_theta * np.cos(phi)).astype(np.float32)
        y = (r * cos_theta).astype(np.float32)
        z = (r * sin_theta * np.sin(phi)).astype(np.float32)

        base = np.stack([x, y, z], axis=1).astype(np.float32)
        self._base_positions = base

        # Random phase so the flicker is uncorrelated between particles.
        self._phase = (np.random.rand(n) * (2.0 * np.pi)).astype(np.float32)

        # Cascade thresholds for reassembly.
        self._stagger = (np.random.rand(n) * STAGGER_MAX).astype(np.float32)

        # Colors: cyberpunk palette - deep navy -> electric blue -> cyan.
        # Red is kept very low on purpose. Under additive glow a particle
        # spends much of its life at high brightness, and any real red
        # content there is what made the cloud wash out to grey-white.
        temps = np.random.rand(n).astype(np.float32)
        r_ch = 0.02 + 0.34 * np.power(temps, 2.5)
        g_ch = 0.16 + 0.72 * np.power(temps, 1.2)
        b_ch = 0.82 + 0.18 * temps
        self._base_colors = np.stack([r_ch, g_ch, b_ch], axis=1).astype(
            np.float32)
        self.colors = self._base_colors.copy()

        # Sizes: WORLD-SPACE radii (see module docstring).
        self.sizes = (PARTICLE_RADIUS_MIN
                      + (PARTICLE_RADIUS_MAX - PARTICLE_RADIUS_MIN)
                      * np.power(np.random.rand(n, 1), 1.6)).astype(np.float32)

        self.velocities.fill(0.0)
        self.lives[:] = 1.0
        self.time = 0.0
        self.state = "ball"
        self.radius = BALL_RADIUS
        self.reassembled = False

        self._apply_ball_shape()

    # ------------------------------------------------------------- rest shape
    def _rest_offsets(self) -> np.ndarray:
        """Local rest offsets: the rotated unit-ball shape at current radius.

        Both the assembled "ball" state and the exploded state's spring target
        read from this, so the shape the embers fall back into is always the
        shape you are currently holding.
        """
        ang = self.time * ROTATION_SPEED
        cos_a, sin_a = math.cos(ang), math.sin(ang)
        bx = self._base_positions[:, 0]
        by = self._base_positions[:, 1]
        bz = self._base_positions[:, 2]
        rx = bx * cos_a + bz * sin_a
        ry = by
        rz = -bx * sin_a + bz * cos_a
        return np.stack([rx, ry, rz], axis=1).astype(np.float32) * self.radius

    def _apply_ball_shape(self) -> None:
        """Snap every particle onto its rest position around the centre."""
        offsets = self._rest_offsets()
        # Gentle liveness wobble. It MUST scale with the ball radius: a fixed
        # world-space offset would be a huge fraction of a small, closed-fist
        # ball and make it look like it is shaking apart.
        wobble = (0.04 * self.radius
                  * np.sin(self.time * 1.7 + self._phase * 0.5))
        self.positions[:] = self.center + offsets
        self.positions[:, 1] += wobble

    # ----------------------------------------------------------------- update
    def update(self, dt: float, target_center=None, openness: float = 1.0) -> None:
        """Advance the simulation by `dt` seconds.

        `openness` is the hand's continuous openness (0 = fist, 1 = flat
        palm). It drives both the ball radius and, while exploding, how hard
        the embers are pulled back together.
        """
        self.time += dt
        self.reassembled = False

        self._update_openness(dt, openness)

        if self.state == "ball":
            self._update_ball(dt, target_center)
        elif self.state == "exploding":
            self._update_exploding(dt, target_center)
        # "settled" -> nothing to do until reset_ball()

    def _update_openness(self, dt: float, openness: float) -> None:
        """Smooth the incoming openness and chase the ball radius with it."""
        self._openness_target = float(np.clip(openness, 0.0, 1.0))
        # Second, gentler smoothing stage on top of the tracker's.
        a = 1.0 - math.exp(-dt / 0.09)
        self._openness += (self._openness_target - self._openness) * a

        target_r = BALL_RADIUS * max(MIN_BALL_RADIUS_FRAC, self._openness)
        self.radius += (target_r - self.radius) * min(1.0, RADIUS_FOLLOW * dt)

    @property
    def close_amount(self) -> float:
        """0 = hand wide open (cloud hangs loose), 1 = fist (fully gathered)."""
        return float(1.0 - self._openness)

    @property
    def openness(self) -> float:
        """Smoothed hand openness currently driving the field, 0..1."""
        return self._openness

    def _follow_center(self, dt: float, target_center) -> None:
        """Frame-rate independent exponential follow of the palm position."""
        if target_center is None:
            return
        target = np.asarray(target_center, dtype=np.float32)
        alpha = 1.0 - math.exp(-CENTER_FOLLOW * dt)
        self.center += (target - self.center) * alpha

    def _update_ball(self, dt: float, target_center) -> None:
        self._follow_center(dt, target_center)
        self._apply_ball_shape()
        self.velocities.fill(0.0)
        # The ball is fully formed, so embers are at full heat.
        self.lives[:] = 1.0
        self._shade_from_life()

    def _update_exploding(self, dt: float, target_center) -> None:
        """Burst apart under tension, gathering as the hand closes.

        There is deliberately no gravity and no floor collision: the embers
        separate radially, air drag bleeds off the burst velocity, and a
        spring holds every ember at a fixed distance from its home position
        on the ball. That spring's strength is `close_amount`, so the whole
        cloud mirrors the hand continuously instead of only snapping shut at
        the very end of a fist.
        """
        # The centre keeps following the hand even mid-explosion, so the
        # embers always gather toward wherever your palm is right now.
        self._follow_center(dt, target_center)

        close = self.close_amount
        pos = self.positions
        vel = self.velocities

        # Per-particle effective close. Staggering the thresholds means the
        # cloud collapses in a cascade instead of snapping rigid shut.
        span = max(1e-3, 1.0 - STAGGER_MAX)
        eff = np.clip((close - self._stagger) / span, 0.0, 1.0)

        home = self.center + self._rest_offsets()
        delta = home - pos

        # Spring toward home, scaled by how closed the hand is.
        acc = delta * (RETURN_SPRING * eff)[:, None]

        # Turbulence while loose; it dies away as the hand closes so the
        # final gather is clean.
        turb = TURBULENCE * (1.0 - eff)
        if np.any(turb > 1e-4):
            ph = self._phase + self.time * 2.1
            acc[:, 0] += np.sin(ph * 1.7) * turb
            acc[:, 1] += np.cos(ph * 1.3) * turb
            acc[:, 2] += np.sin(ph * 0.9 + 1.7) * turb

        vel += acc * dt

        # Damping: plain air drag when loose, spring damping once returning.
        # The exponential form keeps this stable at any frame rate.
        rate = AIR_DRAG * (1.0 - 0.55 * eff) + RETURN_DAMPING * eff
        vel *= np.exp(-rate * dt)[:, None]

        pos += vel * dt

        # Soft world bounds: turn the particle back with heavy damping
        # rather than bouncing it off a hard wall, so the cloud eases to a
        # stop instead of sloshing. Keeping +z tight also guarantees the
        # embers stay in front of the camera.
        bounds = (
            (0, -BOUND_X, BOUND_X),
            (1, BOUND_Y_MIN, BOUND_Y_MAX),
            (2, BOUND_Z_MIN, BOUND_Z_MAX),
        )
        for axis, lo, hi in bounds:
            p = pos[:, axis]
            v = vel[:, axis]

            below = p < lo
            if np.any(below):
                p[below] = lo
                v[below] = np.where(v[below] < 0.0, -v[below] * BOUND_DAMPING,
                                    v[below])

            above = p > hi
            if np.any(above):
                p[above] = hi
                v[above] = np.where(v[above] > 0.0, -v[above] * BOUND_DAMPING,
                                    v[above])

        # ---- life: cool down while open, re-ignite while closing --------
        decay = LIFE_DECAY_PER_SEC * (1.0 - close)
        regen = LIFE_REGEN_PER_SEC * close
        self.lives += (regen - decay) * dt
        np.clip(self.lives, 0.0, 1.0, out=self.lives)
        self._shade_from_life()

        # ---- re-arm when the cloud has actually gathered ----------------
        # Threshold scales with the ball radius so a small, tightly-closed
        # ball demands a proportionally tighter gather.
        mean_dist = float(np.mean(np.linalg.norm(delta, axis=1)))
        tol = max(REARM_DIST_MIN, REARM_DIST_FRAC * float(self.radius))
        if close >= REARM_CLOSE and mean_dist < tol:
            self._finish_reassembly()
            return

        # Only allow the cloud to die out completely when the hand is open.
        if close <= 0.02 and np.all(self.lives <= 0.0):
            self.state = "settled"

    def _finish_reassembly(self) -> None:
        """The embers have re-formed a ball - adopt it and flag a re-arm."""
        # Re-derive the rest shape from where the embers actually ended up, so
        # the ball forms exactly around the gathered cloud with no visible pop.
        inv = 1.0 / max(self.radius, 1e-3)
        local = (self.positions - self.center) * inv

        # Normalise to the canonical RMS for a uniform ball. The embers arrive
        # from a spread-out cloud, so without this a few stragglers would be
        # baked into the rest shape as permanent outliers and every later ball
        # would come back lumpy and oversized.
        rms = float(np.sqrt(np.mean(np.sum(local ** 2, axis=1))))
        if rms > 1e-4:
            local *= UNIT_BALL_RMS / rms
        self._base_positions = local.astype(np.float32)

        self.velocities.fill(0.0)
        self.lives[:] = 1.0
        self._shade_from_life()
        self.state = "ball"
        self.reassembled = True

    def _shade_from_life(self) -> None:
        """Derive tint from the palette: hot cyan when lit, deep navy as it dies."""
        heat = self.lives.reshape(-1, 1)
        # Red falls off fastest, blue lingers -> embers sink into deep blue
        # as they cool instead of turning into dull grey.
        self.colors[:, 0] = self._base_colors[:, 0] * (0.22 + 0.78 * heat[:, 0])
        self.colors[:, 1] = self._base_colors[:, 1] * (0.45 + 0.55 * heat[:, 0])
        self.colors[:, 2] = self._base_colors[:, 2] * (0.72 + 0.28 * heat[:, 0])

    # --------------------------------------------------------------- explosion
    def explode(self, center=None) -> None:
        """Trigger an outward explosion from the current ball center."""
        if self.state != "ball":
            return
        if center is not None:
            self.center = np.asarray(center, dtype=np.float32)

        # Direction from center to each particle
        dirs = self.positions - self.center
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        # Particles sitting exactly at the centre get a random direction so
        # they still fly somewhere sensible instead of staying put.
        degenerate = (norms[:, 0] < 1e-3)
        if np.any(degenerate):
            dirs[degenerate] = np.random.normal(size=(int(degenerate.sum()), 3))
            norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-3)
        dirs = dirs / norms

        # Random outward speed
        speeds = (EXPLOSION_SPEED_MIN
                  + (EXPLOSION_SPEED_MAX - EXPLOSION_SPEED_MIN)
                  * np.random.rand(self.n, 1)).astype(np.float32)
        self.velocities = dirs * speeds

        # NO upward kick and NO gravity: the burst is purely radial so the
        # cloud expands symmetrically around the explosion point and then
        # hangs there. An upward bias here would make the whole cloud
        # slowly drift up out of frame.

        # Small swirl component, applied perpendicular to the burst
        # direction so it does not bias the overall expansion.
        swirl = 0.35
        self.velocities[:, 0] += -dirs[:, 1] * swirl * np.random.rand(self.n)
        self.velocities[:, 2] +=  dirs[:, 1] * swirl * np.random.rand(self.n)

        self.state = "exploding"
        self.lives[:] = 1.0
        self._shade_from_life()
        # Fresh cascade so a second explosion gathers differently.
        self._stagger = (np.random.rand(self.n) * STAGGER_MAX).astype(np.float32)

    @property
    def is_settled(self) -> bool:
        return self.state == "settled"

    # ----------------------------------------------------------- buffer writers
    def positions_bytes(self) -> bytes:
        return self.positions.astype(np.float32).tobytes()

    def colors_bytes(self) -> bytes:
        return self.colors.astype(np.float32).tobytes()

    def sizes_bytes(self) -> bytes:
        return self.sizes.astype(np.float32).tobytes()

    def lives_bytes(self) -> bytes:
        return self.lives.astype(np.float32).tobytes()
