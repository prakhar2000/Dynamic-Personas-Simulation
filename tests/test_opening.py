import json

from trustsim.dialogue import Seed, Turn
from trustsim.simulation.opening import OpeningReplay, replay_opening
from trustsim.simulation.trust import update_trust

from helpers import FakeCritic


def test_each_opening_comment_is_rated_for_the_other_speaker_with_only_what_came_before(cast, seed):
    critic = FakeCritic()
    replay_opening(seed, cast, critic)
    assert critic.calls == [("bob", "alice"), ("alice", "bob"), ("bob", "alice")]
    assert critic.shown == [1, 2, 3]


def test_only_the_reader_s_trust_moves_by_the_trust_rule(cast, seed):
    replay = replay_opening(seed, cast, FakeCritic([0.1, 0.5, 0.3]))
    start = cast.starting_trust
    b_first = update_trust(start, 0.1, cast.personas["B"], start)
    a_second = update_trust(start, 0.5, cast.personas["A"], start)
    b_third = update_trust(b_first, 0.3, cast.personas["B"], start)
    assert [step.rating for step in replay.steps] == [0.1, 0.5, 0.3]
    assert [step.trust for step in replay.steps] == [
        {"A": start, "B": b_first},
        {"A": a_second, "B": b_first},
        {"A": a_second, "B": b_third},
    ]
    assert replay.trust == {"A": a_second, "B": b_third}
    assert replay.personas == {"alice": "A", "bob": "B"}


def test_a_heated_opening_starts_the_agents_lower_than_a_friendly_one(cast, seed):
    heated = replay_opening(seed, cast, FakeCritic(then=0.1)).trust
    friendly = replay_opening(seed, cast, FakeCritic(then=0.6)).trust
    for persona_id in ("A", "B"):
        assert heated[persona_id] < cast.starting_trust < friendly[persona_id]
    assert cast.band(heated["A"]) == "middle"
    assert cast.band(heated["B"]) == "low"


def test_empty_opening_comments_are_skipped(cast):
    seed = Seed(
        "c2", (Turn("alice", "Please cite a source."), Turn("bob", "  "), Turn("alice", ""))
    )
    critic = FakeCritic([0.2])
    replay = replay_opening(seed, cast, critic)
    assert critic.calls == [("bob", "alice")]
    assert [step.rating for step in replay.steps] == [0.2, None, None]
    assert replay.rated == 1
    assert replay.steps[1].trust == replay.steps[2].trust == replay.trust


def test_replay_survives_saving_and_loading(cast, seed):
    replay = replay_opening(seed, cast, FakeCritic([0.2, 0.9, 0.4]))
    assert OpeningReplay.from_record(json.loads(json.dumps(replay.to_record()))) == replay
