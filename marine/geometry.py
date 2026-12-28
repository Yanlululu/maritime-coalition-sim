"""Substep-chord collision/coverage geometry reused from the existing project.

Source: a141af7/usv_marine_monitoring_base/env/geometry.py. Generalized minimum
member count; no inherited controller, task deadlines or safety projection.
The monitor is exact for linear chords, not for the continuous RK4 ODE path.
"""
import numpy as np

TAU = 2. * np.pi


def norm_sq(x):
    return np.einsum('...i,...i->...', x, x)


def swept_distance_sq(start, end):
    delta = end - start
    fraction = np.clip(-np.einsum('...i,...i->...', start, delta) /
                       np.maximum(norm_sq(delta), 1.e-30), 0., 1.)
    return norm_sq(start + fraction[..., None] * delta)


def max_gap(relative):
    if len(relative) < 2:
        return TAU
    angles = np.sort(np.arctan2(relative[:, 1], relative[:, 0]))
    return float(np.max(np.diff(np.r_[angles, angles[0] + TAU])))


def coverage(relative, r_min, r_max, gap_max, min_members=3):
    distances = norm_sq(relative)
    effective = (distances >= r_min ** 2) & (distances <= r_max ** 2)
    gap = max_gap(relative[effective])
    return int(effective.sum()) >= min_members and gap <= gap_max, effective, gap


def roots(a, b, c):
    if abs(a) < 1.e-13:
        values = [] if abs(b) < 1.e-13 else [-c / b]
    else:
        d = b * b - 4 * a * c
        if d < 0:
            return []
        q = -.5 * (b + np.copysign(np.sqrt(d), b))
        values = [-b / (2 * a)] if q == 0 else [q / a, c / q]
    return [float(x) for x in values if 0 < x < 1]


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def threshold_fractions(start, end, r_min, r_max, gap_max):
    delta = end - start
    cuts = [0., 1.]
    c, s = np.cos(gap_max), np.sin(gap_max)
    rotation = np.array([[c, s], [-s, c]])
    rotated, rd = start @ rotation, delta @ rotation
    for i in range(len(start)):
        a, b = delta[i] @ delta[i], 2 * (start[i] @ delta[i])
        for radius in (r_min, r_max):
            cuts += roots(a, b, start[i] @ start[i] - radius ** 2)
        for j in range(len(start)):
            if i != j:
                cuts += roots(cross(rd[i], delta[j]), cross(rotated[i], delta[j]) + cross(rd[i], start[j]),
                              cross(rotated[i], start[j]))
    return np.unique(cuts)


def advance_hold_event(hold, start, end, h, r_min, r_max, gap_max, required_hold, safe=True, min_members=3):
    """Return (timer, confirmed, reset_count, completion_offset) along a chord.

    Threshold roots partition every radial and pairwise angular crossing.
    This catches invalid intervals even when both endpoints are valid.
    The offset is measured from the start, not rounded to the substep end.
    None means that confirmation was not reached. The world orders this event
    against collision entry before accepting any part of the trial substep.
    """
    if not safe or len(start) < min_members:
        return 0., False, int(hold > 0), None
    end_ok, effective, gap = coverage(end, r_min, r_max, gap_max, min_members)
    start_ok = coverage(start, r_min, r_max, gap_max, min_members)[0]
    smallest = swept_distance_sq(start, end)
    largest = np.maximum(norm_sq(start), norm_sq(end))
    throughout = (smallest >= r_min ** 2) & (largest <= r_max ** 2)
    possible = (smallest <= r_max ** 2) & (largest >= r_min ** 2)
    # Certified invalidity avoids quadratic root partitioning for the common
    # approach/timeout state. These bounds preserve the exact Boolean rule.
    if possible.sum() < min_members:
        return 0., False, int(hold > 0), None
    constant_membership = np.all(throughout | (smallest > r_max ** 2) | (largest < r_min ** 2))
    if constant_membership and throughout.sum() >= min_members:
        angle_bound = 2 * np.max(np.linalg.norm((end - start)[throughout], axis=1)) / r_min
        if max_gap(end[throughout]) - angle_bound > gap_max:
            return 0., False, int(hold > 0), None
    if throughout.sum() >= min_members:
        bound = 2 * np.max(np.linalg.norm((end - start)[throughout], axis=1)) / r_min
        if max_gap(end[throughout]) + bound <= gap_max:
            initial = hold if start_ok else 0.
            value = min(required_hold, initial + h)
            complete = value >= required_hold - 1.e-10
            offset = min(h, max(0., required_hold - initial)) if complete else None
            return value, complete, int(hold > 0 and not start_ok), offset
    cuts = threshold_fractions(start, end, r_min, r_max, gap_max)
    resets = 0
    if not start_ok:
        resets += int(hold > 0)
        hold = 0.
    for a, b in zip(cuts[:-1], cuts[1:]):
        valid = coverage(start + .5 * (a + b) * (end - start), r_min, r_max, gap_max, min_members)[0]
        if valid:
            needed = max(0., required_hold - hold)
            duration = (b - a) * h
            if needed <= duration + 1.e-10:
                return required_hold, True, resets, min(h, a * h + needed)
            hold += duration
        else:
            resets += int(hold > 0)
            hold = 0.
    if not end_ok:
        resets += int(hold > 0)
        hold = 0.
    return float(hold), False, resets, None


def advance_hold(hold, start, end, h, r_min, r_max, gap_max, required_hold, safe=True, min_members=3):
    """Compatibility view of :func:`advance_hold_event` without the event offset."""
    return advance_hold_event(hold, start, end, h, r_min, r_max, gap_max,
                              required_hold, safe=safe, min_members=min_members)[:3]


def contact_fractions(start, end, clearance):
    """First entry into the open clearance disk on each linear relative chord.

    Infinity means no violation in [0, 1]. Touching tangentially or stopping
    exactly at the boundary is not an entry. A boundary start moving inward is
    an event at zero; do not advance through it to manufacture positive time.
    """
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    delta = end - start
    a = norm_sq(delta)
    b = 2. * np.einsum('...i,...i->...', start, delta)
    c = norm_sq(start) - clearance**2
    result = np.full(c.shape, np.inf)
    inside = c < 0.
    result[inside] = 0.
    crossing = (~inside) & (a > 1.e-28) & (swept_distance_sq(start, end) < clearance**2)
    disc = np.maximum(0., b*b - 4.*a*c)
    # Stable roots prevent cancellation on short near-contact chords.
    q = -.5 * (b + np.copysign(np.sqrt(disc), b))
    with np.errstate(divide='ignore', invalid='ignore'):
        first = np.minimum(q/a, c/q)
    first = np.where((c == 0.) & (b < 0.), 0., first)
    use = crossing & np.isfinite(first) & (first < 1.)
    result[use] = np.maximum(0., first[use])
    return result
