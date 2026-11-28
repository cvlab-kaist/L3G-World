"""L3G-Mem: adaptive Gaussian memory and online reconstruction."""


def get_model(name):
    """Resolve the architecture named in the released L3G-Mem configuration."""
    if name != "l3g-mem_ar_spawn_refine_vae":
        raise ValueError(f"Unknown L3G-Mem architecture: {name}")
    from .model import L3GMem

    return L3GMem
