"""Opening replay: the trust each persona brings into the generated turns, from the real opening.

It runs once per conversation, before either experiment, and both experiments start from its
result. Static keeps that trust fixed; dynamic keeps updating it.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from trustsim.dialogue import Seed
from trustsim.personas.cast import Cast, assign_personas, partner
from trustsim.simulation.conversation import Rater
from trustsim.simulation.trust import update_trust


@dataclass(frozen=True)
class OpeningStep:
    """One real opening comment as its reader took it, and both personas' trust after it.
    rating is None for an empty comment, which is skipped."""

    speaker_id: str
    rating: float | None
    trust: Mapping[str, float]


@dataclass(frozen=True)
class OpeningReplay:
    """A real opening replayed through the critic and the trust rule. trust is where both
    experiments start each persona."""

    conversation_id: str
    personas: Mapping[str, str]
    steps: tuple[OpeningStep, ...]
    trust: Mapping[str, float]

    @property
    def rated(self) -> int:
        """How many opening comments the critic rated."""
        return sum(step.rating is not None for step in self.steps)

    def to_record(self) -> dict[str, Any]:
        """Plain values for a JSONL record."""
        return asdict(self)

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "OpeningReplay":
        """Rebuild a replay saved with to_record."""
        return cls(
            conversation_id=record["conversation_id"],
            personas=dict(record["personas"]),
            steps=tuple(
                OpeningStep(step["speaker_id"], step["rating"], dict(step["trust"]))
                for step in record["steps"]
            ),
            trust=dict(record["trust"]),
        )


def replay_opening(seed: Seed, cast: Cast, critic: Rater) -> OpeningReplay:
    """Both personas start at the cast's starting trust. The critic rates each real opening
    comment for its reader, with only the comments so far as context, and the reader's trust
    moves by the same rule as in the dynamic experiment, so a heated opening starts the agents
    lower than a friendly one. Empty comments carry no tone, so they are skipped."""
    personas = assign_personas(seed)
    trust = {persona_id: cast.starting_trust for persona_id in personas.values()}
    steps = []
    for index, turn in enumerate(seed.opening):
        rating = None
        if turn.text.strip():
            reader = partner(personas, turn.speaker_id)
            rating = critic.rate(reader, seed.opening[: index + 1])
            reader_id = personas[reader]
            trust[reader_id] = update_trust(
                trust[reader_id], rating, cast.personas[reader_id], cast.starting_trust
            )
        steps.append(OpeningStep(turn.speaker_id, rating, dict(trust)))
    return OpeningReplay(seed.conversation_id, personas, tuple(steps), dict(trust))
