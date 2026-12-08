"""Inert boundary policy for any future consumer of CV evidence (CV-E3 infrastructure; ADR-025 Decision 11).

Nothing imports this module at runtime. ``analyst.v2`` never receives CV evidence, and ``analyst.v3`` does not exist.
The module fixes, as tested data, the language a future consumer must never produce from ``model_output``:
ground truth, causal explanation, probability, or verified identity. It also fixes the evidence-level rule that
``origin`` can never be promoted. It is a deny-list tripwire, not a validator for free text; a future analyst must
still use closed templates.
"""

from __future__ import annotations

import re
from typing import Final

from aether.cv.registry import KIND_ORIGINS

PROHIBITED: Final[dict[str, tuple[str, ...]]] = {
    "ground_truth": (
        r"\bground[- ]truth\b",
        r"\bconfirm(?:s|ed|ing)?\b",
        r"\bverif(?:y|ies|ied)\b",
        r"\bprov(?:e|es|ed|en)\b",
        r"\bdefinitely\b",
        r"\bcertainly\b",
        r"\bthere (?:is|are) (?:a |\d+ )?buildings?\b",
        r"\bactual(?:ly)? (?:buildings?|structures?)\b",
    ),
    "causal": (
        r"\bcaused?\b",
        r"\bdue to\b",
        r"\bbecause of\b",
        r"\bresult(?:ed|s)? (?:of|from)\b",
        r"\bconstruct(?:ed|ion)\b",
        r"\bdemoli(?:shed|tion)\b",
        r"\bnew (?:building|structure|development)s?\b",
        r"\b(?:appeared|disappeared|removed)\b",
        r"\bsupports?\b",
        r"\bexplains?\b",
    ),
    "probability": (
        r"\bprobabilit(?:y|ies)\b",
        r"\blikelihood\b",
        r"\b\d+(?:\.\d+)?\s?% (?:chance|likely|probability|confiden)",
        r"\bconfidence\b",
        r"\bcalibrated\b",
        r"\blikely\b",
    ),
    "identity": (
        r"\bsame (?:building|structure|object)\b",
        r"\bidentical (?:building|structure|object)\b",
        r"\bverified identity\b",
        r"\bidentified as\b",
    ),
    "quality": (r"\baccura(?:te|cy)\b", r"\bbest\b", r"\bstate[- ]of[- ]the[- ]art\b", r"\bvalidated\b"),
}
_COMPILED: Final = {cat: tuple(re.compile(p, re.IGNORECASE) for p in pats) for cat, pats in PROHIBITED.items()}

# The only renderings the contracts permit (postprocess §8, match §9, fusion §3). Placeholders in braces.
PERMITTED_TEMPLATES: Final = (
    "detected as {class} by model {model_id} v{version} at score threshold {tau_det} (uncalibrated)",
    "detected in the {date_b} image and not detected in the {date_a} image at the reporting threshold",
    "detected in the {date_a} image and not detected in the {date_b} image at the reporting threshold",
    "possible match (registration {status})",
    "VHR image acquired {date} ({n} days {side} Sentinel-2 period {period}, {start}–{end})",
    "detection lies {relation} the change event within a positional tolerance of {tau_geo} m",
)


def violations(text: str) -> list[tuple[str, str]]:
    """Every (category, matched phrase) the text contains, in category order."""
    out: list[tuple[str, str]] = []
    for cat, pats in _COMPILED.items():
        for p in pats:
            for m in p.finditer(text):
                out.append((cat, m.group(0)))
    return out


def origin_promotion_allowed(kind: str, new_origin: str) -> bool:
    """A model-derived kind can only ever carry ``model_output``; it can never become ground truth or observation."""
    return new_origin in KIND_ORIGINS.get(kind, frozenset())
