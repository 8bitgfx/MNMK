"""A binary log-loss budget for delayed labels, relative to issued frozen forecasts."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite, log2, nextafter
from threading import Lock


@dataclass(frozen=True)
class BudgetForecast:
    ticket: int
    probability: float


class BinaryLossBudget:
    """Single-process ledger. Each call to issue reserves before returning.

    budget_factor=2 bounds total excess binary log loss by ln(2). Factors apply
    to the distributions actually passed and returned (scalar P(y=1)). Use one
    live ledger per contract and settle unique tickets on their issuing ledger.
    Reissuing a prediction counts as another decision. Restarting starts a new
    budget; persistence, identity mapping and distributed serving are caller concerns.
    """

    def __init__(self, budget_factor=2, *, credit_bits=48):
        cap = Fraction(budget_factor)
        if cap < 1:
            raise ValueError("budget_factor must be at least one")
        if type(credit_bits) is not int or credit_bits < 1:
            raise ValueError("credit_bits must be a positive integer")
        # Round liability upward after each operation. Cap and initial state
        # lie on the grid. This bounds arithmetic growth across long streams.
        # Extra credit bits bank more realized gains for large pending batches.
        self._scale = (1 << credit_bits) * cap.denominator
        self._limit = int(cap * self._scale)
        self._units = self._scale
        self._pending = {}
        self._next = 0
        self._lock = Lock()
        self._batch_policy = None

    @classmethod
    def for_delayed_batches(
        cls, max_outstanding: int, probability_floor: float, *, budget_factor=2
    ):
        """Allocate a share of available log credit to each arriving forecast.

        Size the credit grid for a whole outstanding batch at the supplied
        class-probability floor. These settings affect allocation efficiency.
        The hard budget still applies if the queue or probability range changes.
        """
        if type(max_outstanding) is not int or max_outstanding < 1:
            raise ValueError("max_outstanding must be a positive integer")
        if not 0 < probability_floor <= 0.5:
            raise ValueError("probability_floor must be in (0, 0.5]")
        bits = ceil(-log2(probability_floor))
        ledger = cls(budget_factor, credit_bits=bits * max_outstanding)
        ledger._batch_policy = (max_outstanding, bits)
        return ledger

    @property
    def available_factor(self):
        """Cap divided by conservative current liability, for allocation policies."""
        with self._lock:
            return Fraction(self._limit, self._units)

    def issue(
        self, frozen: float, proposed: float, *, max_factor=None
    ) -> BudgetForecast:
        """Project a proposed probability into this ticket's affordable interval."""
        p, r = float(frozen), float(proposed)
        if not (0 < p < 1 and isfinite(r) and 0 <= r <= 1):
            raise ValueError("Expected 0 < frozen < 1 and 0 <= proposed <= 1")
        request = Fraction(max_factor) if max_factor is not None else None
        if request is not None and request < 1:
            raise ValueError("max_factor must be at least one")
        base = Fraction(p)
        with self._lock:
            room = Fraction(self._limit, self._units)
            if request is None and self._batch_policy is not None:
                count, bits = self._batch_policy
                share = (log2(room.numerator) - log2(room.denominator)) / count
                power = min(bits, max(0.0, share))
                # Scale the integer and fractional powers separately so that
                # tiny probability floors cannot overflow a machine float.
                whole = int(power)
                request = (1 << whole) * Fraction(2 ** (power - whole))
            k = min(request, room) if request is not None else room
            lower, upper = base / k, 1 - (1 - base) / k
            q = float(min(upper, max(lower, Fraction(r))))
            # Score the actual returned float; rounding the exact projection
            # outward would otherwise invalidate the ticket at a boundary.
            if not lower <= Fraction(q) <= upper:
                q = nextafter(q, p)
            served = Fraction(q)
            ratios = ((1 - base) / (1 - served), base / served)
            reserve = max(ratios)
            after = self._units * reserve
            units = -(-after.numerator // after.denominator)
            if units > self._limit:
                raise ArithmeticError("Projected ticket exceeded available budget")
            ticket = self._next
            self._pending[ticket] = (ratios, reserve)
            self._units = units
            self._next += 1
            return BudgetForecast(ticket, q)

    def settle(self, ticket: int, label: int) -> None:
        """Replace the ticket's worst case with the observed excess loss."""
        if label not in (0, 1):
            raise ValueError("Expected a binary label")
        with self._lock:
            ratios, reserve = self._pending[ticket]
            after = self._units * ratios[int(label)] / reserve
            self._units = -(-after.numerator // after.denominator)
            del self._pending[ticket]
