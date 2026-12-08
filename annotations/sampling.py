"""Seeded stratified draw of the features to annotate, no hand choice."""
import itertools


def stratified_draw(pools, n, rng, population=None):
    # equal allocation, the odd item goes to the first stratum; population: the full size of each pool when the pools hold only a random part of it
    sizes = (n - n // 2, n // 2)
    drawn = {}
    for stratum, size in zip(pools, sizes):
        picks = rng.sample(population=pools[stratum], k=size)
        drawn[stratum] = [(*item, stratum, size / (population or {}).get(stratum, len(pools[stratum]))) for item in picks]
    return drawn


def alternate(drawn):
    # strata alternate, so any prefix of the items keeps the mix
    return [item for pair in itertools.zip_longest(*drawn.values()) for item in pair if item]
