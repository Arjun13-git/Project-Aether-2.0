"""Provider-neutral analyst configuration (C8A §9.3, §9.6; Stage 8 C1, C3, C6).

``(provider, provider_tier, model)`` is operational configuration. It selects an adapter and enters the request
identity; it never alters Aether's evidence or validation semantics. Settings come from ``AETHER_LLM_*``:

- ``AETHER_LLM_PROVIDER``: ``none`` (default: analyst unavailable) or ``gemini``. ``provider.fake.v1`` is injected
  by tests and never selectable from the environment;
- ``AETHER_LLM_TIER``: the external name of ``provider_tier`` (``free`` / ``paid`` / ``not_applicable``);
- ``AETHER_LLM_MODEL``, ``AETHER_LLM_THINKING_LEVEL``, ``AETHER_LLM_MAX_OUTPUT_TOKENS``, ``AETHER_LLM_ALLOW_PREVIEW``;
- ``AETHER_LLM_API_KEY``: provider-neutral secret, passed explicitly to the adapter.

Any configured-but-invalid value fails fast with :class:`AnalystConfigError`, whose message never contains the key.
A Gemini configuration is selectable only if its exact conformance tuple has passed the live gate (§9.6) and is
listed in :data:`GEMINI_CONFORMED_TUPLES`.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from aether.analyst import canonical
from aether.analyst.disclosure import disclosure_for
from aether.analyst.provider import PROVIDER_TIERS, AnalystProvider, CapabilityError, require_capabilities
from aether.analyst.versions import ANALYST_V2_SCHEMA_SHA256


class AnalystConfigError(Exception):
    """A configured analyst provider is unusable. ``code`` is stable; the message never includes secrets."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class ConformanceTuple:
    """C8A §9.6: the exact combination a live gate run certified."""

    sdk_version: str
    model_id: str
    api_surface: str
    response_schema_sha256: str
    adapter_version: str
    model_config_json: str  # canonical JSON of model_config


# Filled only from a passing live gate record (docs/phase-3/GEMINI-CONFORMANCE.md). Empty: CG3–CG7 have not run.
GEMINI_CONFORMED_TUPLES: Final[frozenset[ConformanceTuple]] = frozenset()

_PREVIEW_MARKERS: Final = ("-latest", "-exp", "-preview")


def normalise_tier(value: str | None) -> str | None:
    """``AETHER_LLM_TIER`` → ``provider_tier`` (trimmed, lower-case). No aliases are accepted."""
    if value is None:
        return None
    return value.strip().lower() or None


def conformance_tuple(provider: AnalystProvider, model_config: Mapping[str, Any], sdk_version: str) -> ConformanceTuple:
    return ConformanceTuple(
        sdk_version=sdk_version,
        model_id=provider.model_id,
        api_surface=str(model_config.get("api_surface")),
        response_schema_sha256=ANALYST_V2_SCHEMA_SHA256,
        adapter_version=provider.adapter_version,
        model_config_json=canonical.canonical_bytes(dict(model_config)).decode("ascii"),
    )


def installed_sdk_version() -> str | None:
    try:
        return importlib.metadata.version("google-genai")
    except importlib.metadata.PackageNotFoundError:
        return None


def build_analyst_provider(
    settings: Any,
    *,
    conformed: frozenset[ConformanceTuple] = GEMINI_CONFORMED_TUPLES,
    http_client: Any = None,
) -> tuple[AnalystProvider, dict[str, Any]] | None:
    """``(provider, model_config)`` for the configured analyst, ``None`` when none is configured.

    Raises :class:`AnalystConfigError` for every configured-but-unusable combination (fail fast, fail closed).
    """
    name = (settings.llm_provider or "none").strip().lower()
    if name in ("", "none"):
        return None
    if name == "fake":
        raise AnalystConfigError("provider_not_selectable", "provider.fake.v1 is injected by tests only")
    if name != "gemini":
        raise AnalystConfigError("provider_unknown", f"unknown analyst provider {name!r}")

    tier = normalise_tier(settings.llm_tier)
    if tier is None:
        raise AnalystConfigError("provider_tier_required", "AETHER_LLM_TIER is required for provider gemini")
    if tier not in PROVIDER_TIERS:
        raise AnalystConfigError("provider_tier_invalid", f"AETHER_LLM_TIER must be one of {sorted(PROVIDER_TIERS)}")
    if disclosure_for(name, tier) is None:
        raise AnalystConfigError("provider_tier_not_implemented", f"({name}, {tier}) has no frozen disclosure")

    model = (settings.llm_model or "").strip()
    if not model:
        raise AnalystConfigError("model_required", "AETHER_LLM_MODEL must be an exact stable model ID")
    if any(m in model for m in _PREVIEW_MARKERS) and not settings.llm_allow_preview:
        raise AnalystConfigError("model_not_stable", f"{model!r} is an alias, experimental or preview model")

    from aether.analyst.providers import gemini  # SDK import only when Gemini is configured

    sdk = installed_sdk_version()
    if sdk is None or sdk != gemini.GEMINI_SDK_VERSION:
        raise AnalystConfigError("sdk_version_mismatch", f"google-genai {sdk} installed, {gemini.GEMINI_SDK_VERSION} pinned")
    try:
        model_config = gemini.gemini_model_config(
            thinking_level=(settings.llm_thinking_level or "").strip().lower(),
            max_output_tokens=settings.llm_max_output_tokens,
        )
    except ValueError as exc:
        raise AnalystConfigError("model_config_invalid", str(exc)) from None

    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key is not None else ""
    if not key.strip():
        raise AnalystConfigError("api_key_required", "AETHER_LLM_API_KEY is not set")
    provider = gemini.GeminiProvider(api_key=key, model_id=model, provider_tier=tier, http_client=http_client)
    del key
    try:
        require_capabilities(provider)
    except CapabilityError as exc:
        raise AnalystConfigError("capability_missing", str(exc)) from None
    if conformance_tuple(provider, model_config, sdk) not in conformed:
        raise AnalystConfigError(
            "provider_not_conformed",
            "this (sdk, model, api, schema, adapter, model_config) tuple has not passed the live conformance gate",
        )
    return provider, model_config
