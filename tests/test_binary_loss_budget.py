from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import product
from math import nextafter

import pytest

from residual_memory_adapter import BinaryLossBudget


def ratios(frozen, served):
    p, q = Fraction(frozen), Fraction(served)
    return (1 - p) / (1 - q), p / q


@pytest.mark.parametrize("credit_bits", [1, 48, 8000])
def test_exact_cap_every_outcome_and_settlement_order(credit_bits):
    for outcomes in product([0, 1], repeat=4):
        bank = BinaryLossBudget(2, credit_bits=credit_bits)
        settled = Fraction(1)
        outstanding = {}

        def check():
            worst = settled
            for pair in outstanding.values():
                worst *= max(pair)
            assert worst <= 2 / bank.available_factor <= 2

        def add(p, q):
            forecast = bank.issue(p, q, max_factor=Fraction(7, 5))
            outstanding[forecast.ticket] = ratios(p, forecast.probability)
            check()

        def resolve(ticket):
            nonlocal settled
            y = outcomes[ticket]
            bank.settle(ticket, y)
            settled *= outstanding.pop(ticket)[y]
            check()

        add(0.2, 1.0)
        add(0.8, 0.0)
        resolve(1)
        add(0.17, 0.71)
        add(0.7, 0.18)
        for ticket in [2, 0, 3]:
            resolve(ticket)
        with pytest.raises(KeyError):
            bank.settle(1, 0)


def test_no_credit_extreme_floats_and_bad_inputs():
    bank = BinaryLossBudget(1)
    for p in [nextafter(0.0, 1.0), 0.3, nextafter(1.0, 0.0)]:
        for r in [0, 1]:
            forecast = bank.issue(p, r, max_factor=2)
            assert forecast.probability == p
            with pytest.raises(ValueError):
                bank.settle(forecast.ticket, 2)
            bank.settle(forecast.ticket, 1)
    with pytest.raises(ValueError):
        bank.issue(0, 0.5, max_factor=2)
    with pytest.raises(ValueError):
        bank.issue(0.9, 0.5, max_factor=0.5)
    assert bank.available_factor == 1
    with pytest.raises(ValueError):
        BinaryLossBudget(2, credit_bits=0)


def test_concurrent_issue_spends_one_shared_budget():
    bank = BinaryLossBudget(2)
    with ThreadPoolExecutor(max_workers=8) as pool:
        batch = list(pool.map(lambda _: bank.issue(0.5, 1, max_factor=2), range(100)))
    assert len({f.ticket for f in batch}) == len(batch)
    assert sum(f.probability != 0.5 for f in batch) == 1
    for f in batch:
        bank.settle(f.ticket, 0)
    assert bank.available_factor == 1


def test_batch_policy_shares_credit_even_if_more_rows_arrive():
    ledger = BinaryLossBudget.for_delayed_batches(4, 1e-12)
    tickets = [ledger.issue(0.5, 1) for _ in range(12)]
    assert all(0.5 < item.probability < 0.6 for item in tickets)
    worst = Fraction(1)
    for item in reversed(tickets):
        worst *= max(ratios(0.5, item.probability))
        ledger.settle(item.ticket, 0)
    assert worst <= 2
