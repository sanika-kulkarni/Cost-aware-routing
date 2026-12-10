"""Circuit-breaker reliability: random operation sequences checked against safety and LIVENESS invariants.
Liveness is the one example tests miss: 'a tier can never become permanently dead'."""
from hypothesis import given, settings, strategies as st

from gateway.breaker import CircuitBreaker, State

SETTINGS = settings(max_examples=300, deadline=None)
op = st.one_of(st.just("allow"), st.just("success"), st.just("failure"), st.just("release"),
               st.tuples(st.just("advance"), st.floats(0, 100)))


def make(threshold, rec, hmax):
    t = [0.0]
    return CircuitBreaker("b", failure_threshold=threshold, recovery_s=rec, half_open_max=hmax, clock=lambda: t[0]), t


def apply(b, t, o):
    if o == "allow":
        before = b.state
        ok = b.allow()
        return before, ok
    if isinstance(o, tuple):
        t[0] += o[1]
    else:
        getattr(b, {"success": "record_success", "failure": "record_failure", "release": "release_probe"}[o])()
    return None, None


@SETTINGS
@given(st.lists(op, max_size=60), st.integers(1, 5), st.floats(1, 60), st.integers(1, 3))
def test_safety_open_never_admits_closed_always_admits(ops, threshold, rec, hmax):
    b, t = make(threshold, rec, hmax)
    for o in ops:
        before, ok = apply(b, t, o)
        if before is State.OPEN:
            assert ok is False
        if before is State.CLOSED:
            assert ok is True
        assert b.state in State


@SETTINGS
@given(st.lists(op, max_size=60), st.integers(1, 5), st.floats(1, 60), st.integers(1, 3))
def test_liveness_never_permanently_dead(ops, threshold, rec, hmax):
    """Whatever happened (including probes that never reported back), after enough quiet time a call is admitted."""
    b, t = make(threshold, rec, hmax)
    for o in ops:
        apply(b, t, o)
    t[0] += rec * 2 + 1
    b.allow()                       # may consume/transition
    t[0] += rec * 2 + 1
    assert b.allow() is True


@SETTINGS
@given(st.integers(1, 5), st.floats(1, 60), st.integers(1, 3), st.integers(1, 20))
def test_half_open_admits_at_most_half_open_max_at_one_instant(threshold, rec, hmax, tries):
    b, t = make(threshold, rec, hmax)
    for _ in range(threshold):
        b.record_failure()
    assert b.state is State.OPEN
    t[0] += rec
    admitted = sum(b.allow() for _ in range(tries))
    assert admitted == min(hmax, tries)


@SETTINGS
@given(st.integers(1, 6), st.integers(0, 12))
def test_trips_after_exactly_threshold_consecutive_failures(threshold, n_fail):
    b, _ = make(threshold, 30, 1)
    for _ in range(n_fail):
        b.record_failure()
    assert (b.state is State.OPEN) == (n_fail >= threshold)


@SETTINGS
@given(st.integers(2, 6))
def test_a_success_resets_the_consecutive_count(threshold):
    b, _ = make(threshold, 30, 1)
    for _ in range(threshold - 1):
        b.record_failure()
    b.record_success()
    for _ in range(threshold - 1):
        b.record_failure()
    assert b.state is State.CLOSED


def test_failed_probe_reopens_for_a_full_recovery_window():
    b, t = make(1, 30, 1)
    b.record_failure()
    t[0] = 30
    assert b.allow() and b.state is State.HALF_OPEN
    b.record_failure()
    assert b.state is State.OPEN
    t[0] = 59
    assert not b.allow()
    t[0] = 60
    assert b.allow()
