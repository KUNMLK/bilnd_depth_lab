"""Vectorized walking reward and training schedules. No simulator imports."""


def swing_score(height, speed, support, command_speed, target, std):
    import torch
    single = support.sum(dim=1) == 1
    moving = command_speed > 0.1
    quality = torch.exp(-0.5 * ((height - target) / std) ** 2)
    swing = quality * torch.tanh(2.0 * speed) * (~support)
    return swing.sum(dim=1) * (single & moving)


def command_bounds(steps, x_limit, y_limit):
    # 12k control steps of forward practice, then 24k steps of expansion.
    progress = min(1.0, max(0.0, (steps - 12000) / 24000))
    def expand(start, limit):
        if progress == 1.0:
            return tuple(limit)
        return tuple(a + (b - a) * progress for a, b in zip(start, limit))
    return expand((0.3, 0.8), x_limit), expand((-0.15, 0.15), y_limit)


TERRAIN_GROUPS = {
    "rough": ("flat", "boxes", "slope", "downslope"),
    "stair_mix": ("flat", "boxes", "slope", "downslope", "stairs", "downstairs"),
}


def select_terrain(generator, name):
    if name == "mixed":
        return
    options = generator.sub_terrains
    keys = TERRAIN_GROUPS.get(name, (name,))
    if any(key not in options for key in keys):
        raise ValueError(f"Choose mixed, rough, stair_mix or one of {list(options)}")
    generator.sub_terrains = {key: options[key] for key in keys}
    if len(keys) == 1:
        generator.num_cols = 4
        generator.sub_terrains[name].proportion = 1.0
