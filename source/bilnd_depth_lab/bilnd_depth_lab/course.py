"""Single-tile, straight G1 evaluation course. All distances are in metres."""
import math

import numpy as np
import trimesh

from .terrains import PIT

SIZE = (22.0, 4.2)
SPAWN = (2.0, SIZE[1] / 2, 0.0)
FINISH = 17.0
# Positions relative to the starting base, in the direction of world +X.
UP, TOP, DOWN, GAPS, STONES, RANDOM = 1.6, 3.0, 4.2, 6.6, 9.0, 13.2
SECTIONS = ((UP, "Approach"), (TOP, "01  Stairs up"), (DOWN, "Landing"),
            (DOWN + 1.05, "02  Stairs down"), (GAPS, "Approach to gaps"),
            (STONES, "03  Gaps"), (STONES + 3., "04  Stepping stones"),
            (RANDOM, "Approach to steps"), (RANDOM + 2.8, "05  Random stairs"),
            (FINISH, "Runout"))


def section(x):
    return next((label for end, label in SECTIONS if x < end), "Finish")


def course_mesh(difficulty, cfg):
    """Return one mesh collection and the off-centre spawn expected by TerrainGenerator."""
    if tuple(cfg.size) != SIZE or not 0 <= difficulty <= 1:
        raise ValueError("Unexpected course size or difficulty")
    rng = np.random.default_rng(cfg.seed)
    parts = []

    def slab(start, end, height=0., y=0., width=SIZE[1], bottom=PIT):
        box = trimesh.creation.box(extents=(end - start, width, height - bottom))
        box.apply_translation((SPAWN[0] + (start + end) / 2, SPAWN[1] + y, (bottom + height) / 2))
        parts.append(box)

    # Four equal risers, a level landing and four equal drops.
    rise = 0.025 + 0.135 * difficulty
    slab(-SPAWN[0], UP)
    for j in range(3):
        slab(UP + j * .35, UP + (j + 1) * .35, (j + 1) * rise)
    slab(UP + 1.05, DOWN, 4 * rise)
    for j in range(3):
        slab(DOWN + j * .35, DOWN + (j + 1) * .35, (3 - j) * rise)
    slab(DOWN + 1.05, GAPS)

    # Two full-width trenches with a solid landing in between.
    gap = .08 + .24 * difficulty
    slab(GAPS + gap, GAPS + 1.)
    slab(GAPS + 1. + gap, STONES)

    # An odd number of columns puts the centre line on stones, not in a crack.
    spacing = .055 + .145 * difficulty
    side = .60 - spacing
    for row in range(5):
        for col in range(-3, 4):
            dx, dy = rng.uniform(-.12, .12, 2) * spacing
            mid = STONES + (row + .5) * .60 + dx
            z = rng.uniform(-.045, .045) * difficulty
            slab(mid - side / 2, mid + side / 2, z, col * .60 + dy, side)
    slab(STONES + 3., RANDOM)

    rises = rng.uniform(.02 + .05 * difficulty, .045 + .125 * difficulty, 4)
    heights = np.cumsum(np.r_[rises, -rng.permutation(rises)])
    for j, height in enumerate(heights[:-1]):
        slab(RANDOM + .35 * j, RANDOM + .35 * (j + 1), height)
    end = SIZE[0] - SPAWN[0]
    slab(RANDOM + 7 * .35, end)
    slab(-SPAWN[0], end, PIT, bottom=PIT - .1)
    return parts, np.array(SPAWN)


def configure_course(cfg, level, steps, speed):
    """Configure only this playback instance. Keep Student sensors and actor inputs unchanged."""
    from isaaclab.terrains import SubTerrainBaseCfg

    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("The course runs along +X. Use a positive --vx.")
    gen = cfg.scene.terrain.terrain_generator
    gen.num_rows = gen.num_cols = 1
    gen.size = SIZE
    gen.border_width = 4.
    gen.sub_terrains = {"course": SubTerrainBaseCfg(function=course_mesh, proportion=1.)}
    gen.difficulty_range = ((level + .5) / 9,) * 2
    gen.use_cache = False
    cfg.curriculum.terrain_levels = None
    dt = cfg.sim.dt * cfg.decimation
    if steps is None:
        steps = math.ceil((1.6 * FINISH / speed + 5.) / dt)
    # The vector environment automatically resets on timeout. Give the recorder
    # the entire requested budget, even at speeds below 0.5 m/s.
    cfg.episode_length_s = (steps + 2) * dt
    cfg.viewer.eye = (-2.8, 1.65, 1.38)
    cfg.viewer.lookat = (.85, 0., -.25)
    return steps


def result(x, y, z):
    if abs(y) >= SIZE[1] / 2 or x < -SPAWN[0]:
        return "off course"
    if z < .2:
        return "below track"
    if x >= FINISH:
        return "finish"
    return None
