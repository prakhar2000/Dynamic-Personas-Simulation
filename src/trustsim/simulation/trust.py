"""The trust update: how the receiver's trust moves after one rated message."""

from trustsim.personas.cast import Persona

NEUTRAL_RATING = 0.5  # the critic's anchor for ordinary, polite discussion
TRUST_DECIMALS = 6  # keeps float noise from pushing trust across a mood-band edge


def update_trust(trust: float, rating: float, persona: Persona, baseline: float) -> float:
    """The receiver's trust after one rated message:

        step = alpha_up   * (rating - 0.5) * (1 - trust) / (1 - baseline)   if rating >= 0.5
        step = alpha_down * (rating - 0.5) * trust / baseline               if rating < 0.5
        new trust = trust + step + forgiveness * (baseline - trust)

    The step shrinks as trust nears the edge it is moving toward, so a run of warm or hostile
    messages settles trust at a level that matches their tone instead of pinning it at 1 or 0,
    and one message can always move it back. At the baseline the step is alpha * (rating - 0.5).
    alpha_down applies below 0.5 and alpha_up above it, so a persona can lose trust faster than
    it regains it. The forgiveness term pulls trust back toward the baseline, so one bad message
    fades unless it is repeated. The result is clamped to [0, 1] only as a guard for extreme
    settings; with the configured personas trust never reaches either end.
    """
    if not 0 <= rating <= 1:
        raise ValueError(f"rating must be between 0 and 1, got {rating}")
    if not 0 < baseline < 1:
        raise ValueError(f"baseline must be strictly between 0 and 1, got {baseline}")
    if rating >= NEUTRAL_RATING:
        step = persona.alpha_up * (rating - NEUTRAL_RATING) * (1 - trust) / (1 - baseline)
    else:
        step = persona.alpha_down * (rating - NEUTRAL_RATING) * trust / baseline
    moved = trust + step + persona.forgiveness * (baseline - trust)
    return round(min(1.0, max(0.0, moved)), TRUST_DECIMALS)
