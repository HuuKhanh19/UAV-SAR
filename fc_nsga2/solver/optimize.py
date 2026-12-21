import numpy as np


def initial_population(instance, size, seed):
    rng = np.random.default_rng(seed)
    x = rng.random((size, 3 * instance.n))
    # Vary selection density to seed the full energy range. Identical for both algorithms.
    densities = np.linspace(0, 1, size)
    for i, density in enumerate(densities):
        chosen = rng.random(instance.n) < density
        x[i, :instance.n] = np.where(chosen, rng.uniform(0, .5, instance.n), rng.uniform(.5, 1, instance.n))
    return x
