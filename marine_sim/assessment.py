"""Score recorded observation geometry and elapsed time from sampled positions."""

from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations, pairwise
from math import atan2, degrees, dist, hypot, inf, isclose, isfinite


Point = tuple[float, float]


@dataclass(frozen=True)
class Criteria:
    min_members: int
    max_members: int
    radius_min_m: float
    radius_max_m: float
    gap_max_deg: float
    clearance_m: float
    hold_s: float

    def __post_init__(self) -> None:
        if any(type(n) is not int for n in (self.min_members, self.max_members)):
            raise ValueError("Member limits must be integers")
        if not 1 <= self.min_members <= self.max_members:
            raise ValueError("Require 1 <= min_members <= max_members")
        thresholds = (self.radius_min_m, self.radius_max_m, self.gap_max_deg,
                      self.clearance_m, self.hold_s)
        if not all(isfinite(value) for value in thresholds):
            raise ValueError("Observation thresholds must be finite")
        if not 0 <= self.radius_min_m < self.radius_max_m:
            raise ValueError("Require 0 <= radius_min_m < radius_max_m")
        if not 0 < self.gap_max_deg <= 360:
            raise ValueError("Require 0 < gap_max_deg <= 360")
        if self.clearance_m < 0 or self.hold_s <= 0:
            raise ValueError("Clearance must be nonnegative and hold duration positive")


def _check_point(point: Point) -> None:
    if len(point) != 2 or not all(isfinite(value) for value in point):
        raise ValueError("Expected two finite planar coordinates")


def _at_most(value: float, bound: float) -> bool:
    return value <= bound or isclose(value, bound, rel_tol=1e-12, abs_tol=1e-12)


def closest_pair(vessels: dict[str, Point]) -> tuple[float, tuple[str, str] | None]:
    """Return the shortest recorded separation and IDs, resolving ties by ID."""
    for point in vessels.values():
        _check_point(point)
    closest, pair = inf, None
    for first, second in combinations(sorted(vessels), 2):
        separation = dist(vessels[first], vessels[second])
        if separation < closest:
            closest, pair = separation, (first, second)
    return closest, pair


def geometry(member_xy: list[Point], site_xy: Point,
             criteria: Criteria) -> tuple[bool, int, float]:
    """Return validity, annulus count and largest cyclic gap (in degrees).

    Every assigned member participates in the separation check. A member
    at the site itself has no bearing and contributes no directional coverage.
    """
    _check_point(site_xy)
    inside = 0
    bearings = []
    for point in member_xy:
        _check_point(point)
        dx, dy = point[0] - site_xy[0], point[1] - site_xy[1]
        radius = hypot(dx, dy)
        if _at_most(criteria.radius_min_m, radius) and _at_most(radius, criteria.radius_max_m):
            inside += 1
            if radius > 0:
                bearings.append(degrees(atan2(dy, dx)))

    gap = 360.0
    if len(bearings) >= 2:
        bearings.sort()
        wraparound_gap = bearings[0] + 360.0 - bearings[-1]
        gap = max(wraparound_gap, max(b - a for a, b in pairwise(bearings)))
    minimum_separation = min((dist(a, b) for a, b in combinations(member_xy, 2)), default=inf)
    valid = (len(member_xy) <= criteria.max_members
             and len(bearings) >= criteria.min_members
             and _at_most(gap, criteria.gap_max_deg)
             and _at_most(criteria.clearance_m, minimum_separation))
    return valid, inside, gap


def maintained(previous_s: float, previous_valid: bool, current_valid: bool, delta_s: float) -> float:
    """Accumulate the sample interval only when both bounding observations pass."""
    if not all(isfinite(value) and value >= 0 for value in (previous_s, delta_s)):
        raise ValueError("Hold and interval durations must be finite and nonnegative")
    if not previous_valid or not current_valid:
        return 0.0
    # Preserve decimal sample periods such as 0.2 seconds across many ticks.
    return float(Decimal(str(previous_s)) + Decimal(str(delta_s)))
