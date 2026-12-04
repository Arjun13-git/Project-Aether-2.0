"""Synthetic source records for the analyst packet builder (pure; no database, nothing committed).

Shapes mirror what Phase 2 persists (``services/change_persistence.py``): the same evidence kinds,
fact keys (including the non-allow-listed ones, e.g. the co-registration ``gate`` string, STAC item
IDs, grid hashes and the AOI name) and measurement columns. IDs are derived from names, so every
build of the same scenario is identical.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import replace
from datetime import date
from typing import Any

from aether.analyst.packet import EvidenceSource, MeasurementSource, RunSource

RUN_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
PROJECT_ID = uuid.UUID("22222222-2222-4222-8222-222222222222")
AOI_ID = uuid.UUID("33333333-3333-4333-8333-333333333333")
OTHER_RUN_ID = uuid.UUID("44444444-4444-4444-8444-444444444444")
OTHER_AOI_ID = uuid.UUID("55555555-5555-4555-8555-555555555555")

GATE = "residual > max_residual_px → coregistration_failed; not assessable → coregistration_not_verified"
AOI_NAME = "Secret <AOI> name {{prompt}}"
STAC_ID = "S2B_10SFH_20230612_0_L2A"
CATEGORIES = ("veg_loss", "veg_gain", "water_increase", "water_decrease", "built_bare_increase", "other_significant")
ALGORITHM_VERSIONS = {"change": "change.index_diff.v1", "coregistration": "coreg.phase_corr.v1", "mask": "mask.scl.v1"}


def ev_id(name: str) -> str:
    return "ev_" + hashlib.sha256(name.encode()).hexdigest()[:32]


def ms_id(name: str) -> str:
    return "ms_" + hashlib.sha256(name.encode()).hexdigest()[:32]


class World:
    """One synthetic run's records. Mutate the public lists to build adversarial variants."""

    def __init__(
        self,
        *,
        n_events: int = 3,
        outcome: str = "completed",
        status: str = "succeeded",
        run_type: str = "change",
        areas: list[float] | None = None,
        blocking: tuple[str, ...] = (),
        coreg_status: str = "ok",
    ) -> None:
        self.run = RunSource(
            id=RUN_ID,
            project_id=PROJECT_ID,
            aoi_id=AOI_ID,
            type=run_type,
            status=status,
            outcome=outcome if status == "succeeded" else None,
            period_a_start=date(2023, 6, 1),
            period_a_end=date(2023, 7, 15),
            period_b_start=None if run_type == "snapshot" else date(2024, 6, 1),
            period_b_end=None if run_type == "snapshot" else date(2024, 7, 15),
            algorithm_versions=dict(ALGORITHM_VERSIONS),
        )
        self.run_evidence: list[EvidenceSource] = []
        self.aoi_evidence: list[EvidenceSource] = []
        self.measurements: list[MeasurementSource] = []
        completed = outcome == "completed"
        run_lims = [{"code": c, "blocking": True} for c in blocking]

        self.aoi_evidence.append(
            self._ev(
                "aoi",
                "aoi_measurement",
                {
                    "aoi_id": str(AOI_ID),
                    "name": AOI_NAME,
                    "geometry_hash": "f" * 64,
                    "utm_epsg": 32610,
                    "crs": "EPSG:4326",
                    "normalization": ["../../../secret"],
                    "grid_hash": "a" * 64,
                },
                run_bound=False,
            )
        )
        self._m("aoi", "aoi_area", "value", 5_290_000.0, "m2")

        self.run_evidence.append(
            self._ev(
                "coverage",
                "coverage_statistic",
                {
                    "outcome": outcome,
                    "run_type": "change",
                    "coverage_index": "ndvi",
                    "period_a": ["2023-06-01", "2023-07-15"],
                    "period_b": ["2024-06-01", "2024-07-15"],
                    "item_ids_used": {"a": [STAC_ID], "b": [STAC_ID]},
                    "observation_ids": {"a": ["obs-1"], "b": ["obs-2"]},
                    "mask_profile": "mask.scl.v1",
                    "composite": "composite.median_index.v1",
                    "grid_hash": "a" * 64,
                    "epsg": 32610,
                    "api_key": "API_KEY=sk-test-123",
                },
                limitations=run_lims,
            )
        )
        self._m("coverage", "observations_usable.a", "count", 5.0, "count")
        self._m("coverage", "observations_usable.b", "count", 5.0, "count")
        self._m("coverage", "aoi_grid_area", "value", 5_290_000.0, "m2")
        if completed:
            self._m("coverage", "joint_coverage", "fraction", 0.97, "1", denominator=("aoi_grid_area", "coverage"))
        else:
            self._m(
                "coverage",
                "joint_coverage",
                "fraction",
                None,
                "1",
                reason="not_applicable",
                denominator=("aoi_grid_area", "coverage"),
            )

        self.run_evidence.append(
            self._ev(
                "coreg",
                "coregistration_check",
                {
                    "method": "coreg.phase_corr.v1",
                    "estimator": "skimage.registration.phase_cross_correlation (upsampled)",
                    "status": coreg_status,
                    "support_reason": "none",
                    "window": "rows 0:230, cols 0:230 (G10)",
                    "gate": GATE,
                    "outcome": outcome,
                    "grid_hash": "a" * 64,
                    "epsg": 32610,
                },
            )
        )
        self._m("coreg", "coreg_residual", "value", 0.12, "px")
        self._m("coreg", "coreg_pcc_error", "value", 0.99, "1")

        for index, periods in (("ndvi", "abd"), ("ndwi", "ab"), ("mndwi", "abd"), ("ndbi", "abd")):
            for p in periods:
                period = "delta" if p == "d" else p
                name = f"idx:{index}:{period}"
                self.run_evidence.append(
                    self._ev(
                        name,
                        "index_statistic",
                        {
                            "index": index,
                            "period": period,
                            "formula": "(nir - red) / (nir + red)",
                            "grid": "G10",
                            "typical_correlate": "vegetation",
                            "composite_strategy": "per_observation_index_then_temporal_median",
                            "observation_ids": ["obs-1"],
                            "outcome": outcome,
                            "epsg": 32610,
                        },
                    )
                )
                q = f"index_delta.{index}" if period == "delta" else f"index.{index}"
                self._m(name, q, "median", -0.031 if period == "delta" else 0.41, "1")

        if completed:
            self.run_evidence.append(
                self._ev(
                    "summary",
                    "change_summary",
                    {
                        "mode": "robust",
                        "coregistration_status": coreg_status,
                        "outcome": outcome,
                        "change_version": "change.index_diff.v1",
                        "algorithm_versions": dict(ALGORITHM_VERSIONS),
                        "parameters": {"k": "3.0"},
                        "parameters_calibration": "untuned engineering defaults (C5 §9), not calibrated values",
                        "changed_area_semantics": "union of retained event pixels (C-17)",
                        "vector_artifact": "change_events.gpkg (layer change_events, UTM, FID = event_label)",
                        "grid_hash": "a" * 64,
                    },
                    limitations=[{"code": "thresholds_untuned", "blocking": False}, *run_lims],
                )
            )
            self._m("summary", "joint_valid_area", "value", 5_100_000.0, "m2")
            self._m("summary", "change_event_count", "count", float(n_events), "count")
            self._m("summary", "changed_area", "value", 10_000.0 * n_events, "m2")
            self._m("summary", "changed_fraction", "fraction", 0.002, "1", denominator=("joint_valid_area", "summary"))
            self._m("summary", "changed_area.veg_gain", "value", None, "m2", reason="insufficient_support")
            areas = areas if areas is not None else [1000.0 * (i + 1) for i in range(n_events)]
            for label in range(1, n_events + 1):
                name = f"event:{label}"
                self.run_evidence.append(
                    self._ev(
                        name,
                        "change_event",
                        {
                            "event_label": label,
                            "category": CATEGORIES[label % len(CATEGORIES)],
                            "index_flags": {"ndvi": ["-", "0"], "mndwi": ["0"], "ndbi": ["0", "+"]},
                            "mode": "robust",
                            "touches_aoi_boundary": label == 1,
                            "category_note": "typical-correlate label of an index change, not a land-cover or object claim",
                            "confidence_band_note": "rule-based data-quality indicator (C5 §8), not a calibrated probability",
                            "geometry_note": "EPSG:4326 copy; authoritative geometry is change_events.gpkg",
                            "change_version": "change.index_diff.v1",
                            "grid_hash": "a" * 64,
                            "epsg": 32610,
                        },
                        limitations=[{"code": "thresholds_untuned", "blocking": False}, *run_lims],
                        band="lower" if blocking else "moderate",
                    )
                )
                self._m(name, "event_area", "value", areas[label - 1], "m2")
                self._m(name, "event_pixel_count", "count", areas[label - 1] / 100.0, "count")
                self._m(name, "event_strength", "median", None, "1", reason="robust_reference_unavailable")

    def _ev(
        self,
        name: str,
        kind: str,
        facts: dict[str, Any],
        *,
        limitations: list[dict[str, Any]] | None = None,
        band: str = "n/a",
        run_bound: bool = True,
    ) -> EvidenceSource:
        return EvidenceSource(
            evidence_id=ev_id(name),
            project_id=PROJECT_ID,
            analysis_run_id=RUN_ID if run_bound else None,
            kind=kind,
            facts=facts,
            limitations=limitations or [],
            confidence_band=band,
            content_sha256=hashlib.sha256(f"content:{name}".encode()).hexdigest(),
        )

    def _m(
        self,
        ev_name: str,
        quantity: str,
        statistic: str,
        value: float | None,
        unit: str,
        *,
        reason: str | None = None,
        denominator: tuple[str, str] | None = None,
    ) -> None:
        self.measurements.append(
            MeasurementSource(
                measurement_id=ms_id(f"{ev_name}:{quantity}:{statistic}"),
                evidence_id=ev_id(ev_name),
                quantity=quantity,
                statistic=statistic,
                status="available" if value is not None else "unavailable",
                value=value,
                unavailable_reason=reason if value is None else None,
                unit=unit,
                denominator_quantity=denominator[0] if denominator else None,
                denominator_measurement_id=ms_id(f"{denominator[1]}:{denominator[0]}:value") if denominator else None,
                n_samples=None,
            )
        )

    def args(self) -> tuple[RunSource, list[EvidenceSource], list[EvidenceSource], list[MeasurementSource]]:
        return self.run, list(self.run_evidence), list(self.aoi_evidence), list(self.measurements)

    def replace_evidence(self, evidence_id: str, **changes: Any) -> None:
        self.run_evidence = [replace(e, **changes) if e.evidence_id == evidence_id else e for e in self.run_evidence]

    def replace_facts(self, evidence_id: str, **facts: Any) -> None:
        ev = next(e for e in self.run_evidence if e.evidence_id == evidence_id)
        self.replace_evidence(evidence_id, facts={**ev.facts, **facts})


def build_world_packet_hex(n_events: int) -> str:
    """Entry point for the separate-process reproducibility test: ``sha256 + ':' + bytes hex``."""
    from aether.analyst.packet import build_packet

    p = build_packet(*World(n_events=n_events).args())
    return p.packet_sha256 + ":" + p.canonical_json.hex()
