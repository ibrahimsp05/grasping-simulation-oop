from .base_sampler import BaseSampler
from .sphere_sampler import SphereSampler

SAMPLERS: dict[str, type[BaseSampler]] = {cls.name: cls for cls in (SphereSampler,)}

__all__ = ["BaseSampler", "SphereSampler", "SAMPLERS"]
