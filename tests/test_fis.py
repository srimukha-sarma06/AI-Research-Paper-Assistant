import itertools

import numpy as np

from backend.services.keywords import fis


def test_every_input_combination_fires_a_rule():
    grid = np.linspace(0, 1, 6)
    dead = [c for c in itertools.product(grid, repeat=4)
            if fis.score(*c) == 0.0 and not (c[1] < 0.2 or c[3] < 0.2 or c[0] < 0.2)]
    assert not dead, f"{len(dead)} unscored combos, e.g. {dead[:3]}"


def test_monotone_in_the_obvious_directions():
    base = dict(salience=0.9, specificity=0.6, coherence=0.9, novelty=1.0)
    best = fis.score(**base)
    assert best > 0.75
    assert fis.score(**{**base, "specificity": 0.05}) < 0.3      # generic terms
    assert fis.score(**{**base, "novelty": 0.05}) < 0.3          # duplicate set
    assert fis.score(**{**base, "salience": 0.05}) < 0.3
    assert fis.score(**{**base, "coherence": 0.5}) < best


def test_shoulders_saturate():
    assert abs(fis.score(0.85, 0.6, 0.85, 1.0) - fis.score(1.0, 0.6, 1.0, 1.0)) < 0.05
