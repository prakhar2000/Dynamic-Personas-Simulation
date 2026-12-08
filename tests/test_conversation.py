import json

import pytest

from trustsim.config import DYNAMIC, EXPERIMENTS, STATIC
from trustsim.simulation.agent import Reply
from trustsim.simulation.conversation import TURN_LIMIT, WALK_AWAY, Simulation, simulate
from trustsim.simulation.trust import update_trust

from helpers import FakeCritic, FakeWriter, ForbiddenCritic

HEATED = {"A": 0.55, "B": 0.30}  # a start a heated opening could leave: A middle, B low


@pytest.fixture
def start(cast):
    """Both personas at the starting trust, as after an opening the critic found ordinary."""
    return {"A": cast.starting_trust, "B": cast.starting_trust}


def test_static_never_calls_the_critic_and_trust_never_moves(cast, seed):
    simulation = simulate(seed, STATIC, cast, FakeWriter(), ForbiddenCritic(), 10, HEATED)
    assert len(simulation.turns) == 10
    assert all(turn.rating is None for turn in simulation.turns)
    assert all(turn.trust == HEATED for turn in simulation.turns)


def test_static_agents_keep_the_mood_of_their_starting_trust(cast, seed):
    writer = FakeWriter()
    simulate(seed, STATIC, cast, writer, None, 6, HEATED)
    for call in writer.calls:
        assert call["mood"] == cast.mood(call["persona_id"], HEATED[call["persona_id"]])[1]
    assert {call["mood"] for call in writer.calls} == {
        cast.personas["A"].moods["middle"],
        cast.personas["B"].moods["low"],
    }


def test_dynamic_starts_from_the_given_trust(cast, seed):
    simulation = simulate(seed, DYNAMIC, cast, FakeWriter(), FakeCritic([0.5]), 1, HEATED)
    moved_a = update_trust(HEATED["A"], 0.5, cast.personas["A"], cast.starting_trust)
    assert simulation.starting_trust == HEATED
    assert simulation.turns[0].mood == "low"  # bob, persona B, writes first
    assert simulation.turns[0].trust == {"A": moved_a, "B": HEATED["B"]}


@pytest.mark.parametrize(
    "bad", [{"A": 0.75}, {"A": 0.75, "B": 0.75, "C": 0.5}, {"A": 0.75, "B": 1.2}]
)
def test_start_must_give_each_persona_a_trust_from_zero_to_one(cast, seed, bad):
    with pytest.raises(ValueError, match="start"):
        simulate(seed, STATIC, cast, FakeWriter(), None, 2, bad)


def test_agents_alternate_starting_with_whoever_did_not_speak_last(cast, seed, start):
    writer = FakeWriter()
    simulate(seed, STATIC, cast, writer, None, 4, start)
    assert [call["speaker_id"] for call in writer.calls] == ["bob", "alice", "bob", "alice"]
    assert [call["persona_id"] for call in writer.calls] == ["B", "A", "B", "A"]


def test_each_agent_sees_the_whole_conversation_so_far(cast, seed, start):
    writer = FakeWriter()
    simulate(seed, STATIC, cast, writer, None, 3, start)
    assert writer.calls[0]["conversation"] == list(seed.opening)
    assert [len(call["conversation"]) for call in writer.calls] == [3, 4, 5]


def test_dynamic_rates_every_message_for_the_agent_receiving_it(cast, seed, start):
    critic = FakeCritic()
    simulate(seed, DYNAMIC, cast, FakeWriter(), critic, 4, start)
    assert critic.calls == [("alice", "bob"), ("bob", "alice"), ("alice", "bob"), ("bob", "alice")]


def test_dynamic_changes_only_the_receivers_trust(cast, seed, start):
    simulation = simulate(seed, DYNAMIC, cast, FakeWriter(), FakeCritic([0.0]), 1, start)
    expected = update_trust(start["A"], 0.0, cast.personas["A"], cast.starting_trust)
    assert simulation.turns[0].rating == 0.0
    assert simulation.turns[0].trust == {"A": expected, "B": start["B"]}


def test_mood_follows_trust_down_after_hostile_messages(cast, seed, start):
    writer = FakeWriter()
    simulate(seed, DYNAMIC, cast, writer, FakeCritic(then=0.0), 8, start)
    alice_moods = [call["mood"] for call in writer.calls if call["speaker_id"] == "alice"]
    trust, expected = start["A"], []
    for _ in alice_moods:
        trust = update_trust(trust, 0.0, cast.personas["A"], cast.starting_trust)
        expected.append(cast.mood("A", trust)[1])
    assert alice_moods == expected
    assert len(set(alice_moods)) > 1


def test_trust_recovers_once_the_hostility_stops(cast, seed, start):
    critic = FakeCritic([0.0, 0.5, 0.0, 0.5], then=0.9)
    simulation = simulate(seed, DYNAMIC, cast, FakeWriter(), critic, 10, start)
    trust_a = [turn.trust["A"] for turn in simulation.turns]
    assert trust_a[-1] > min(trust_a)


def test_conversation_stops_at_the_turn_limit(cast, seed, start):
    simulation = simulate(seed, STATIC, cast, FakeWriter(), None, 10, start)
    assert len(simulation.turns) == 10
    assert simulation.ended_by == TURN_LIMIT


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_walking_away_ends_the_conversation_in_both_experiments(cast, seed, start, experiment):
    writer = FakeWriter([Reply("Fine.", False), Reply("I'm done here, do what you want.", True)])
    simulation = simulate(seed, experiment, cast, writer, FakeCritic(), 10, start)
    assert len(simulation.turns) == 2
    assert simulation.ended_by == WALK_AWAY
    assert simulation.transcript()[-1].text == "I'm done here, do what you want."


def test_both_experiments_start_from_the_same_opening_cast_and_trust(cast, seed):
    static = simulate(seed, STATIC, cast, FakeWriter(), None, 2, HEATED)
    dynamic = simulate(seed, DYNAMIC, cast, FakeWriter(), FakeCritic(), 2, HEATED)
    assert static.opening == dynamic.opening == seed.opening
    assert static.personas == dynamic.personas
    assert static.starting_trust == dynamic.starting_trust == HEATED


def test_transcript_is_the_opening_then_the_generated_turns(cast, seed, start):
    transcript = simulate(seed, STATIC, cast, FakeWriter(), None, 2, start).transcript()
    assert transcript[: len(seed.opening)] == list(seed.opening)
    assert [turn.text for turn in transcript[len(seed.opening) :]] == [
        "Comment number 1.",
        "Comment number 2.",
    ]


def test_lowest_trust_is_the_minimum_either_agent_had(cast, seed, start):
    critic = FakeCritic([0.0, 0.0], then=1.0)
    dynamic = simulate(seed, DYNAMIC, cast, FakeWriter(), critic, 6, start)
    reached = [value for turn in dynamic.turns for value in turn.trust.values()]
    assert dynamic.lowest_trust() == min(reached) < cast.starting_trust
    static = simulate(seed, STATIC, cast, FakeWriter(), None, 6, HEATED)
    assert static.lowest_trust() == HEATED["B"]


def test_simulation_survives_saving_and_loading(cast, seed, start):
    critic = FakeCritic([0.2, 0.9])
    simulation = simulate(seed, DYNAMIC, cast, FakeWriter(), critic, 4, start)
    restored = Simulation.from_record(json.loads(json.dumps(simulation.to_record())))
    assert restored == simulation


def test_dynamic_without_a_critic_is_rejected(cast, seed, start):
    with pytest.raises(ValueError, match="needs a critic"):
        simulate(seed, DYNAMIC, cast, FakeWriter(), None, 2, start)


def test_unknown_experiment_is_rejected(cast, seed, start):
    with pytest.raises(ValueError, match="unknown experiment"):
        simulate(seed, "frozen", cast, FakeWriter(), None, 2, start)
