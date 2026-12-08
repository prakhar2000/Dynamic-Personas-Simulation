import pytest

from trustsim.personas.cast import Persona
from trustsim.simulation.trust import update_trust

BASELINE = 0.75


def persona(alpha_up: float = 0.25, alpha_down: float = 0.50, forgiveness: float = 0.15) -> Persona:
    return Persona("A", "editor", "background", "calm", alpha_up, alpha_down, forgiveness, {})


def after(ratings, p: Persona, trust: float = BASELINE) -> float:
    for rating in ratings:
        trust = update_trust(trust, rating, p, BASELINE)
    return trust


def test_worked_example():
    rude = update_trust(0.75, 0.2, persona(), BASELINE)
    neutral = update_trust(rude, 0.5, persona(), BASELINE)
    apology = update_trust(neutral, 0.9, persona(), BASELINE)
    assert rude == pytest.approx(0.60)
    assert neutral == pytest.approx(0.6225)
    room_up = (1 - 0.6225) / (1 - BASELINE)
    assert apology == pytest.approx(0.6225 + 0.25 * 0.4 * room_up + 0.15 * (0.75 - 0.6225))


def test_at_the_baseline_the_step_is_alpha_times_the_rating_offset():
    no_pull = persona(forgiveness=0)
    assert update_trust(BASELINE, 0.0, no_pull, BASELINE) == pytest.approx(BASELINE - 0.5 * 0.5)
    assert update_trust(BASELINE, 1.0, no_pull, BASELINE) == pytest.approx(BASELINE + 0.25 * 0.5)


def test_neutral_message_at_the_baseline_changes_nothing():
    assert update_trust(BASELINE, 0.5, persona(), BASELINE) == BASELINE


def test_steps_shrink_near_the_edge_trust_is_moving_toward():
    no_pull = persona(forgiveness=0)
    gain_near_top = update_trust(0.9, 1.0, no_pull, BASELINE) - 0.9
    gain_lower = update_trust(0.6, 1.0, no_pull, BASELINE) - 0.6
    drop_near_bottom = 0.2 - update_trust(0.2, 0.0, no_pull, BASELINE)
    drop_higher = 0.6 - update_trust(0.6, 0.0, no_pull, BASELINE)
    assert 0 < gain_near_top < gain_lower
    assert 0 < drop_near_bottom < drop_higher


def test_trust_falls_faster_than_it_recovers():
    no_pull = persona(forgiveness=0)
    drop = BASELINE - update_trust(BASELINE, 0.3, no_pull, BASELINE)
    gain = update_trust(BASELINE, 0.7, no_pull, BASELINE) - BASELINE
    assert drop > gain > 0


def test_forgiveness_pulls_trust_back_toward_the_baseline_from_either_side():
    assert update_trust(0.30, 0.5, persona(), BASELINE) > 0.30
    assert update_trust(0.95, 0.5, persona(), BASELINE) < 0.95


@pytest.mark.parametrize("persona_id", ["A", "B"])
def test_steady_ratings_settle_inside_zero_and_one_in_the_order_of_their_tone(cast, persona_id):
    p = cast.personas[persona_id]
    settled = [after([rating] * 500, p) for rating in (0.0, 0.3, 0.5, 0.7, 1.0)]
    assert 0 < settled[0] < settled[1] < settled[2] < settled[3] < settled[4] < 1
    assert settled[2] == BASELINE


@pytest.mark.parametrize("persona_id", ["A", "B"])
def test_one_insult_after_a_warm_run_still_drops_trust_out_of_high(cast, persona_id):
    p = cast.personas[persona_id]
    warm = after([1.0] * 6, p)
    assert cast.band(warm) == "high"
    assert cast.band(update_trust(warm, 0.0, p, BASELINE)) == "middle"


@pytest.mark.parametrize("persona_id", ["A", "B"])
def test_polite_messages_after_hostility_bring_trust_back_to_high(cast, persona_id):
    p = cast.personas[persona_id]
    rough = after([0.2] * 3, p)
    assert cast.band(rough) in {"middle", "low"}
    assert cast.band(after([0.6] * 10, p, rough)) == "high"


def test_clamp_guards_settings_that_would_overshoot():
    assert update_trust(0.0, 1.0, persona(alpha_up=1.0, forgiveness=0), BASELINE) == 1.0


@pytest.mark.parametrize("rating", [-0.1, 1.1])
def test_rating_outside_zero_to_one_is_rejected(rating):
    with pytest.raises(ValueError, match="rating"):
        update_trust(BASELINE, rating, persona(), BASELINE)


@pytest.mark.parametrize("baseline", [0.0, 1.0])
def test_baseline_must_leave_room_on_both_sides(baseline):
    with pytest.raises(ValueError, match="baseline"):
        update_trust(0.5, 0.5, persona(), baseline)
