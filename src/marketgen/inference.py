"""Update best quotes and apply the same validation rules to all four generators.

Events contain a type, a nanosecond gap, two price changes in ticks, two
quantity changes, a trade offset from the prior bid, and a trade quantity.
Books contain the time, bid, ask and corresponding bid and ask quantities.
"""

from collections import Counter

import numpy as np


def apply(ev, seen, before, tick, close):
    """Return proposed states and rejection codes. Commit only rows with code 0."""
    t, b, a, bq, aq = before.T
    k, dt, db, da, dqb, dqa, off, shares = ev.T
    new = np.column_stack((t + dt, b + db * tick, a + da * tick, bq + dqb, aq + dqa))
    # First matching failure is used for a mutually exclusive audit.
    code = np.select(
        [
            ~seen,
            dt < 0,
            (new[:, 1] <= 0) | (new[:, 2] <= new[:, 1]),
            (new[:, 3:] <= 0).any(1),
            (k == 1) & ((shares <= 0) | (b + off <= 0)),
            (k == 0) & (ev[:, 2:6] == 0).all(1),
            new[:, 0] >= close,
        ],
        [1, 2, 3, 4, 5, 6, 7],
        default=0,
    )
    return new, code


REASONS = ["ok", "numeric", "negative_time", "quote", "depth", "trade", "unchanged", "end"]


END_OF_DAY = REASONS.index("end")


def counter(code):
    hist = np.bincount(code, minlength=len(REASONS))
    return Counter({REASONS[i]: int(v) for i, v in enumerate(hist)})
