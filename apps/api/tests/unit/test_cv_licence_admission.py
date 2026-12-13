"""cv.licence_admission.v1: the S-L1 record is validated field by field and fails closed (no network, no pixels)."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from aether.cv import dataset as D
from aether.cv import licence_admission as L
from aether.cv import versions as V
from aether.cv.annotation import DatasetError

REPO = Path(__file__).resolve().parents[4]
RECORD_PATH = REPO / "docs/cv/naip-licence-admission.v1.json"
RECORD: dict[str, Any] = json.loads(RECORD_PATH.read_text())


def _refused(mutate: Callable[[dict[str, Any]], Any]) -> str:
    d = copy.deepcopy(RECORD)
    mutate(d)
    with pytest.raises(DatasetError) as e:
        L.parse_licence_admission(d)
    assert e.value.code == "licence_not_admitted"
    return str(e.value)


# --- the committed owner decision -------------------------------------------------------------------------------


def test_the_committed_owner_record_validates_and_says_what_was_decided() -> None:
    rec = L.parse_licence_admission(copy.deepcopy(RECORD))
    assert rec == RECORD and rec["version"] == "cv.licence_admission.v1" and rec["decision"] == "accepted"
    p = rec["permissions"]
    assert [p[op]["status"] for op in L.OPERATIONS] == [
        "allowed",
        "allowed",
        "allowed_by_project_interpretation",
        "allowed_by_project_interpretation",
        "allowed",
    ]
    r = p["redistribution"]
    assert r["original_imagery"]["status"] == "not_allowed_by_project_policy"
    assert {r[k]["status"] for k in ("annotations", "model_weights", "metrics")} == {"allowed_by_project_policy"}
    assert r["sas_tokens"]["status"] == "not_allowed"
    assert rec["host_terms_reviewed"]["status"] == "preview_service_accepted_with_risk"
    assert rec["attribution"]["credit_requested"] == (
        "Farm Production and Conservation Business Center (FPAC-BC) Geospatial Enterprise Operations (GEO) Branch"
    )


def test_training_and_weights_are_recorded_as_interpretation_never_as_usda_wording() -> None:
    p = RECORD["permissions"]
    for op in ("training", "derived_weights"):
        assert p[op]["basis"] == "project_interpretation"
        assert "does not mention" in p[op]["note"]
    assert "not USDA wording" in RECORD["licence_statement"]["project_interpretation"]
    assert any("Esri" in u and "claims nothing" in u for u in RECORD["residual_uncertainties"])


def test_evidence_hashes_are_real_or_explicitly_unavailable() -> None:
    ev = RECORD["evidence"]
    hashed = [e for e in ev if e["sha256"] is not None]
    assert len(hashed) == 7 and len({e["sha256"] for e in hashed}) == 7
    missing = [e for e in ev if e["sha256"] is None]
    assert [e["id"] for e in missing] == ["microsoft-services-agreement"]
    assert missing[0]["hash_note"].startswith("unavailable:")


def test_the_committed_record_is_admitted_by_the_dataset_gate(tmp_path: Path) -> None:
    (tmp_path / "licence_admission.json").write_bytes(RECORD_PATH.read_bytes())
    assert D.require_licence_admission(tmp_path) == RECORD


# --- fail closed ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", sorted(L._KEYS))
def test_every_required_key_is_required(key: str) -> None:
    _refused(lambda d: d.pop(key))


def test_unknown_keys_are_refused() -> None:
    _refused(lambda d: d.update(accepted_by="someone"))  # the retired pre-v1 format


@pytest.mark.parametrize("version", ["cv.licence_admission.v2", "cv.licence_admission.v0", "", None])
def test_version_mismatch_is_refused(version: Any) -> None:
    _refused(lambda d: d.update(version=version))


@pytest.mark.parametrize("decision", ["pending", "undecided", "UNDECIDED", "rejected", "", None, "Accepted"])
def test_an_unresolved_or_unknown_decision_is_refused(decision: Any) -> None:
    _refused(lambda d: d.update(decision=decision))


@pytest.mark.parametrize("op", [*L.OPERATIONS, "redistribution"])
def test_a_missing_permission_is_refused(op: str) -> None:
    _refused(lambda d: d["permissions"].pop(op))


@pytest.mark.parametrize("item", L.REDISTRIBUTION_ITEMS)
def test_a_missing_redistribution_item_is_refused(item: str) -> None:
    _refused(lambda d: d["permissions"]["redistribution"].pop(item))


@pytest.mark.parametrize("status", ["permitted", "ALLOWED", "unknown", "", None, "allowed_by_usda"])
def test_permission_values_outside_the_vocabulary_are_refused(status: Any) -> None:
    _refused(lambda d: d["permissions"]["training"].update(status=status))


def test_status_and_basis_must_agree() -> None:
    # an interpretation can never be relabelled as a source fact, nor a policy as either
    _refused(lambda d: d["permissions"]["training"].update(basis="source_fact"))
    _refused(lambda d: d["permissions"]["training"].update(status="allowed"))
    _refused(lambda d: d["permissions"]["redistribution"]["original_imagery"].update(status="not_allowed"))


def test_permission_structure_note_and_citations() -> None:
    _refused(lambda d: d["permissions"]["annotation"].update(note=" "))
    _refused(lambda d: d["permissions"]["annotation"].pop("evidence"))
    _refused(lambda d: d["permissions"]["annotation"].update(evidence=[]))  # a source fact must cite evidence
    _refused(lambda d: d["permissions"]["annotation"].update(evidence=["no-such-evidence"]))
    _refused(lambda d: d["permissions"]["annotation"].update(evidence=["usda-fsa-ap26", "usda-fsa-ap26"]))


def test_sas_tokens_can_never_be_allowed() -> None:
    _refused(lambda d: d["permissions"]["redistribution"].update(sas_tokens=d["permissions"]["redistribution"]["metrics"]))


@pytest.mark.parametrize("field", ["url", "quote", "retrieved", "sha256", "id", "source", "hash_note"])
def test_evidence_fields_are_required(field: str) -> None:
    _refused(lambda d: d["evidence"][0].pop(field))


def test_evidence_list_is_required_and_ids_are_distinct() -> None:
    _refused(lambda d: d.update(evidence=[]))
    _refused(lambda d: d["evidence"][1].update(id=d["evidence"][0]["id"]))
    _refused(lambda d: d["evidence"][0].update(id="Not An Id"))


@pytest.mark.parametrize("sha", ["ED0EBD92" * 8, "ed0ebd92" * 7, "g" * 64, "", 123])
def test_sha256_format_is_enforced(sha: Any) -> None:
    _refused(lambda d: d["evidence"][0].update(sha256=sha))


def test_a_missing_hash_needs_an_explicit_reason() -> None:
    _refused(lambda d: d["evidence"][0].update(sha256=None))  # hash_note does not say 'unavailable:'


@pytest.mark.parametrize(
    "url",
    [
        "http://www.fsa.usda.gov/Internet/FSA_Notice/ap_26.pdf",  # not https
        "https://user:pw@www.fsa.usda.gov/x.pdf",  # credentials
        "https://www.fsa.usda.gov/x.pdf?download=1",  # query string
        "https://www.fsa.usda.gov/x.pdf#page=1",  # fragment
        "https://naipeuwest.blob.core.windows.net/naip/v002/x.tif",  # blob URL
        "ftp://example.org/x",
        "not a url",
        "",
    ],
)
def test_url_requirements(url: str) -> None:
    _refused(lambda d: d["evidence"][0].update(url=url))
    _refused(lambda d: d["host_terms_reviewed"].update(terms_url=url))


@pytest.mark.parametrize(
    "secret",
    [
        "se=2026-12-13T00%3A00%3A00Z&sp=rl&sv=2021-06-08&sr=c&sig=AbCdEfGhIjKlMnOpQrStUvWx%3D",
        "https://naipeuwest.blob.core.windows.net/naip/x.tif?sv=2021-06-08&sig=AbCdEfGhIjKlMnOpQrStUv%3D",
        "sig=AbCdEfGhIjKlMnOpQrStUvWxYz012345",
        "DefaultEndpointsProtocol=https;AccountName=x;AccountKey=abc",
        "AZURE_STORAGE_SAS_TOKEN=abc",
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123",
    ],
)
def test_no_token_signed_url_or_credential_anywhere(secret: str) -> None:
    _refused(lambda d: d["permissions"]["local_processing"].update(note=secret))
    _refused(lambda d: d["residual_uncertainties"].append(secret))
    _refused(lambda d: d["evidence"][2].update(quote=secret))


def test_the_committed_record_contains_no_secret_pattern() -> None:
    assert not any(L._SECRET.search(s) for s in L._strings(RECORD))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("catalogue", "https://earth-search.aws.element84.com/v1"),
        ("collection", "naip-other"),
        ("asset", "rendered_preview"),
        ("blob_host", "naip.s3.amazonaws.com"),
        ("token_endpoint", "https://planetarycomputer.microsoft.com/api/sas/v1/token/other"),
    ],
)
def test_the_admission_covers_only_the_adapter_access_path(key: str, value: str) -> None:
    assert RECORD["access_path"][key] in (
        V.PC_STAC_API,
        V.NAIP_COLLECTION,
        V.NAIP_ASSET_KEY,
        V.NAIP_HREF_HOST,
        V.PC_SAS_TOKEN_URL,
    )
    _refused(lambda d: d["access_path"].update({key: value}))


def test_host_terms_attribution_and_lists() -> None:
    _refused(lambda d: d["host_terms_reviewed"].update(status="accepted"))
    _refused(lambda d: d["host_terms_reviewed"].update(limitations=[]))
    _refused(lambda d: d["attribution"].update(credit_evidence="no-such-evidence"))
    _refused(lambda d: d["attribution"].update(display_string="NAIP imagery"))  # must equal cv.source.v1 §8
    _refused(lambda d: d.update(restrictions=[]))
    _refused(lambda d: d.update(residual_uncertainties=[" "]))
    _refused(lambda d: d["licence_statement"].pop("project_interpretation"))
    _refused(lambda d: d.update(date="12/12/2026"))
    _refused(lambda d: d["evidence"][0].update(retrieved="yesterday"))
    _refused(lambda d: d.update(not_a_legal_opinion=""))


def test_non_object_records_are_refused(tmp_path: Path) -> None:
    for bad in ([], "accepted", None, 1):
        with pytest.raises(DatasetError):
            L.parse_licence_admission(bad)
    (tmp_path / "licence_admission.json").write_text("{not json")
    with pytest.raises(DatasetError) as e:
        D.require_licence_admission(tmp_path)
    assert e.value.code == "licence_not_admitted"


# --- the acquisition gate: the record is validated before any NAIP network access ------------------------------


def _cli_module() -> Any:
    import importlib.util

    path = REPO / "scripts/cv_dataset.py"
    spec = importlib.util.spec_from_file_location("cv_dataset_licence_under_test", path)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every NAIP network entry point raises and is recorded if reached."""
    import urllib.request

    from aether.cv import naip

    reached: list[str] = []

    def trap(name: str) -> Callable[..., Any]:
        def f(*a: Any, **k: Any) -> Any:
            reached.append(name)
            raise AssertionError(f"NAIP network entry point reached: {name}")

        return f

    monkeypatch.setattr(naip, "read_naip", trap("read_naip"))
    monkeypatch.setattr(naip.PlanetaryComputerCatalog, "_client", trap("stac"))
    monkeypatch.setattr(naip.PlanetaryComputerSigner, "token", trap("sas_token"))
    monkeypatch.setattr(naip.GdalAzureOpener, "open", trap("blob_open"))
    monkeypatch.setattr(urllib.request, "urlopen", trap("urlopen"))
    return reached


def _write_record(root: Path, variant: str) -> None:
    d = copy.deepcopy(RECORD)
    if variant == "missing":
        return
    if variant == "not_json":
        (root / "licence_admission.json").write_text("{not json")
        return
    edits: dict[str, Callable[[dict[str, Any]], Any]] = {
        "wrong_version": lambda d: d.update(version="cv.licence_admission.v2"),
        "decision_pending": lambda d: d.update(decision="pending"),
        "invalid_permission": lambda d: d["permissions"]["training"].update(status="permitted"),
        "missing_permission": lambda d: d["permissions"].pop("derived_weights"),
        "access_path_mismatch": lambda d: d["access_path"].update(blob_host="naip.s3.amazonaws.com"),
        "sas_token_inside": lambda d: d["restrictions"].append("sv=2021-06-08&sr=c&sig=AbCdEfGhIjKlMnOpQrStUvWx%3D"),
        "retired_unversioned_format": lambda d: (d.clear(), d.update(condition="S-L1", decision="accepted")),
    }
    edits[variant](d)
    (root / "licence_admission.json").write_text(json.dumps(d))


@pytest.mark.parametrize(
    "variant",
    [
        "missing",
        "not_json",
        "wrong_version",
        "decision_pending",
        "invalid_permission",
        "missing_permission",
        "access_path_mismatch",
        "sas_token_inside",
        "retired_unversioned_format",
    ],
)
def test_acquire_refuses_before_any_naip_network_access(variant: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    reached = _no_network(monkeypatch)
    _write_record(tmp_path, variant)
    cli = _cli_module()
    ns = argparse.Namespace(aoi=str(tmp_path / "never-read.json"), year=2022, split="train")
    with pytest.raises(DatasetError) as e:
        cli.acquire(ns, tmp_path)
    assert e.value.code == "licence_not_admitted"
    assert reached == [] and not (tmp_path / "images").exists() and not (tmp_path / "provenance").exists()


def test_with_the_valid_record_validation_runs_first_then_the_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Positive control: the gate is not vacuous; the reader is reached only after the record validated."""
    import argparse

    from aether.cv import naip

    order: list[str] = []
    real = D.parse_licence_admission

    def validate(d: Any) -> dict[str, Any]:
        order.append("validated")
        return real(d)

    def reader(*a: Any, **k: Any) -> Any:
        order.append("read_naip")
        raise RuntimeError("stop before any network access")

    monkeypatch.setattr(D, "parse_licence_admission", validate)
    monkeypatch.setattr(naip, "read_naip", reader)
    (tmp_path / "licence_admission.json").write_bytes(RECORD_PATH.read_bytes())
    (tmp_path / "aoi.json").write_text(json.dumps({"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [0, 0]]]}))
    with pytest.raises(RuntimeError, match="stop before"):
        _cli_module().acquire(argparse.Namespace(aoi=str(tmp_path / "aoi.json"), year=2022, split="train"), tmp_path)
    assert order == ["validated", "read_naip"]
