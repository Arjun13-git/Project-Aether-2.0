"""Frozen analyst data-use disclosures ``analyst.disclosure.v1`` (C8A §12.1, L-7; amended in place at the Stage 8
gate, C4).

Disclosures are keyed by ``(provider, provider_tier)``. Exactly two exist; any other pair has no disclosure, so no
consent can be acknowledged for it and the analyst is unavailable. No text generalises to another provider or tier.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

DISCLOSURE_VERSION: Final = "analyst.disclosure.v1"

DISCLOSURES: Final[Mapping[tuple[str, str], str]] = {
    ("fake", "not_applicable"): (
        "When you request an AI interpretation, Aether sends this run's evidence packet — its deterministic "
        "measurements, facts and limitations, without geometry, names or imagery — to the configured AI analyst "
        "provider. In this configuration the provider is Aether's offline test provider, so no data leaves Aether. "
        "The analyst only interprets Aether's evidence: it performs no measurements, and every number shown is "
        "inserted by Aether from cited evidence. Its output is accepted only if it passes Aether's validator and is "
        "rendered by Aether's fixed templates. Use of the analyst is subject to the applicable provider terms. "
        "Do not treat the AI interpretation as a new measurement."
    ),
    ("gemini", "free"): (
        "When you request an AI interpretation, Aether sends this run's evidence packet — its deterministic "
        "measurements, facts and limitations, without geometry, names or imagery — to Google's Gemini API on its free "
        "tier. Under Google's terms for that tier, Google may use the content sent and the responses to provide, "
        "improve and develop its products and machine-learning technologies, and human reviewers may read them; Google "
        "asks that no sensitive, confidential or personal information be sent. Use it only for evidence you are content "
        "to share on those terms, such as public demonstration areas. The analyst only interprets Aether's evidence: it "
        "performs no measurements, and every number shown is inserted by Aether from cited evidence. Its output is "
        "accepted only if it passes Aether's validator and is rendered by Aether's fixed templates. Use is subject to "
        "the Gemini API terms. Do not treat the AI interpretation as a new measurement."
    ),
}


def disclosure_for(provider: str, provider_tier: str) -> str | None:
    """The frozen disclosure for this provider and tier, or ``None`` (no consent possible, analyst unavailable)."""
    return DISCLOSURES.get((provider, provider_tier))
