"""Phase 3 analyst version namespace (C8A §10).

Separate from ``aether.science``: the Phase 1/2 version maps are never read or changed here. Stage 2
defines the identifiers the packet carries; Stage 3 adds the validator version and the pinned production
response-schema hash. The remaining Phase 3 versions (policy, prompt, renderer, adapter) are introduced by
the stages that implement them.
"""

from __future__ import annotations

from typing import Final

PACKET_VERSION: Final = "analyst.packet.v2"  # C8A §3 (v1 was retired unimplemented)
CONTRACT_VERSION: Final = "analyst.v2"  # C8A §5
VOCABULARY_VERSION: Final = "analyst.vocab.v1"  # C8A §3.5
TASK: Final = "run_assessment"  # C8A §4: the only Phase 3.0 task
VALIDATOR_VERSION: Final = "analyst.validator.v2"  # C8A §6 (v1 retired, never implemented)
# sha256 of the canonical production analyst.v2 JSON Schema bytes (aether.analyst.schema); pinned so any
# schema change is deliberate (C8A §9.6). It becomes the request key's response_schema_sha256 unless a
# pinned provider projection is used (Stage 8).
ANALYST_V2_SCHEMA_SHA256: Final = "e9801fd57cc659cddcf3f20f4589b9ae5932131be946a7f65e1edff019f6611f"
POLICY_VERSION: Final = "analyst.policy.v1"  # C8A §4 policy rules
PROMPT_VERSION: Final = "analyst.prompt.v1"  # C8A §4 prompt assembly (aether/analyst/prompt.py)
# sha256 of prompts/analyst.prompt.v1.md (the system instruction); pinned so any prompt change is deliberate
# and a version bump (C8A §4, §10). Recorded per session and part of the request key.
PROMPT_SHA256: Final = "72353b0f236eef75ca9cf4da5f939a7581e44713394b5f6fdc1ff7e31fd224ad"
