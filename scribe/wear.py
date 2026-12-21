"""Conditional sampling given a verified lateral width in mm. No time calibration."""

import numpy as np
from scipy.special import ndtr


def draw(width_mm, z):
    c = np.asarray(width_mm, dtype=float)
    if not np.all((c >= 0) & (c <= 5)):
        raise ValueError("Width outside the 0–5 mm range")
    q = np.log1p(c / 0.4) / np.log(11)
    absent = 0.42 - 0.36 * q
    strong = 0.08 + 0.60 * q
    # Unit normal marginals. The plate-wise component shares 40% of score variance.
    shared, edge, runoff = z

    def score(individual):
        u = ndtr(np.sqrt(0.4) * shared + np.sqrt(0.6) * individual)
        # Within each class retain the position in its probability interval.
        return np.where(
            u < absent,
            0.0,
            np.where(
                u < 1 - strong,
                0.08 + 0.42 * (u - absent) / (1 - strong - absent),
                0.5 + 0.5 * (u - 1 + strong) / strong,
            ),
        )

    return q, absent, strong, score(edge), score(runoff)


def settings(width_mm, seed):
    r = np.random.default_rng([seed, 28])
    q, absent, strong, e, f = map(float, draw(width_mm, r.standard_normal(3)))

    def label(x):
        return "absent" if x == 0 else "strong" if x >= 0.5 else "light"

    return dict(
        width_mm=width_mm,
        seed=seed,
        relative_severity=q,
        p_absent=absent,
        p_strong=strong,
        edge_score=e,
        runoff_score=f,
        edge_class=label(e),
        runoff_class=label(f),
    )
