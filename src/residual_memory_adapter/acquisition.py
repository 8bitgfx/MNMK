"""One-step value of perfect early verification for binary decisions."""

import numpy as np


def verification_values(
    probabilities,
    groups,
    forecast_probabilities,
    forecast_groups,
    *,
    false_negative=5.0,
    false_positive=1.0,
    slope=0.125,
):
    """Return direct and downstream expected cost savings for each candidate.

    Each forecast row represents one *other* decision expected before ordinary
    feedback arrives. Source these rows from a known schedule or past traffic.
    Within a group, observing y shifts q to q + k*(y-p); cap k so both branches
    are feasible and average to q. This is a working dependence model, not an
    estimate of causal benefit. Scores compare single queries, not bundles.
    """
    p, q = (np.asarray(v, dtype=float) for v in (probabilities, forecast_probabilities))
    groups, forecast_groups = map(np.asarray, (groups, forecast_groups))
    for values, labels in ((p, groups), (q, forecast_groups)):
        if values.ndim != 1 or labels.shape != values.shape:
            raise ValueError("Supply one group per probability in a 1-D vector.")
        if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError("Probabilities must be finite and in [0, 1].")
    if (
        not np.isfinite([false_negative, false_positive, slope]).all()
        or min(false_negative, false_positive, slope) < 0
    ):
        raise ValueError("Costs and slope must be finite and nonnegative.")

    def risk(prob):
        return np.minimum(false_negative * prob, false_positive * (1 - prob))

    spill = np.zeros_like(p)
    for i, (prior, group) in enumerate(zip(p, groups)):
        if prior == 0 or prior == 1:
            continue
        peers = q[forecast_groups == group]
        k = np.minimum(slope, np.minimum(peers / prior, (1 - peers) / (1 - prior)))
        after_zero = risk(peers - k * prior)
        after_one = risk(peers + k * (1 - prior))
        spill[i] = np.maximum(
            0, risk(peers) - (1 - prior) * after_zero - prior * after_one
        ).sum()
    return risk(p), spill
