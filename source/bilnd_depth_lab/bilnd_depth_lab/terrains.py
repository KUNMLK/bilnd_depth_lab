"""Square 8 m curriculum tiles. Heights are in metres, with spawn at z=0."""
import numpy as np
import trimesh

PIT = -0.85


class Tile:
    def __init__(self, cfg, difficulty):
        if tuple(cfg.size) != (8., 8.) or not 0 <= difficulty <= 1:
            raise ValueError("Expected an 8 m square and difficulty in [0,1]")
        self.rng = np.random.default_rng([int(getattr(cfg, "seed", None) or 0) % 2**32,
                                          int(difficulty * 10**9)])
        self.parts = []

    def rect(self, x, y, w, h, z, bottom=PIT):
        mesh = trimesh.creation.box(extents=(w, h, z - bottom))
        mesh.apply_translation((4 + x, 4 + y, (bottom + z) / 2))
        self.parts.append(mesh)

    def ring(self, inner, outer, z):
        """Four disjoint rectangles. Radii measured along either axis."""
        width = outer - inner
        for side in (-1, 1):
            pos = side * (outer + inner) / 2
            self.rect(pos, 0, width, 2 * outer, z)
            self.rect(0, pos, 2 * inner, width, z)

    def finish(self):
        self.rect(0, 0, 8, 8, PIT, PIT - 0.1)
        return self.parts, np.array([4., 4., 0.])


def gaps(difficulty, cfg):
    tile = Tile(cfg, difficulty)
    tile.rect(0, 0, 2.4, 2.4, 0.)
    width = 0.08 + 0.24 * difficulty
    for start, end in [(1.2, 2.1), (2.1, 3.0), (3.0, 4.)]:
        tile.ring(start + width, end, 0.)
    return tile.finish()


def stepping_stones(difficulty, cfg):
    tile = Tile(cfg, difficulty)
    pitch = 0.60
    gap = 0.055 + 0.145 * difficulty
    width = pitch - gap
    tile.rect(0, 0, 1.8, 1.8, 0.)
    tile.ring(3.3, 4., 0.)
    for i in range(-5, 6):
        for j in range(-5, 6):
            if max(abs(i), abs(j)) <= 1:
                continue
            # Keep an open gap even at the edge of the spawn and landing pads.
            dx, dy = tile.rng.uniform(-0.12, 0.12, 2) * gap
            z = tile.rng.uniform(-0.045, 0.045) * difficulty
            tile.rect(i * pitch + dx, j * pitch + dy, width, width, z)
    return tile.finish()


def random_stairs(difficulty, cfg):
    tile = Tile(cfg, difficulty)
    tile.rect(0, 0, 2.4, 2.4, 0.)
    # Four uneven rises, then descend using the same risers in random order.
    rises = tile.rng.uniform(0.02 + 0.05 * difficulty, 0.045 + 0.125 * difficulty, 4)
    z = 0.
    for i, delta in enumerate(np.r_[rises, -tile.rng.permutation(rises)]):
        z += delta
        tile.ring(1.2 + i * 0.35, 1.2 + (i + 1) * 0.35, float(z) if i < 7 else 0.)
    return tile.finish()
