# CV licence admission contract: `cv.licence_admission.v1`

**Status:** Frozen 2026-12-12 · implements condition S-L1 of `cv.source.v1` §2 · validator `apps/api/src/aether/cv/licence_admission.py` · owner record `docs/cv/naip-licence-admission.v1.json`

This contract defines the record that admits NAIP imagery to Aether. It replaces the unversioned S-L1 record used in Stage E, which could not express a decision per operation. That earlier record was never created for real data.

The record is a project decision based on quoted sources. **It is not a legal opinion.**

## 1. Three bases, never merged

Each permission names its basis, and its status must agree with that basis.

| Basis | Meaning | Statuses |
|---|---|---|
| `source_fact` | USDA or Microsoft says so, in a quoted evidence item | `allowed`, `not_allowed`, `restricted` |
| `project_interpretation` | Aether's conclusion from the sources; not the rights holder's wording | `allowed_by_project_interpretation` |
| `project_policy` | Aether's own choice, whatever the underlying rights | `allowed_by_project_policy`, `not_allowed_by_project_policy` |

A permission with basis `source_fact` or `project_interpretation` must cite at least one evidence id.

## 2. Fields

All keys are required, and no other keys are allowed.

| Key | Content |
|---|---|
| `version` | `"cv.licence_admission.v1"` |
| `condition` | `"S-L1"` |
| `dataset`, `provider`, `source_identifier`, `decision_owner`, `not_a_legal_opinion` | Non-blank text |
| `access_path` | `catalogue`, `collection`, `asset`, `blob_host` and `token_endpoint`, each **equal to** the `cv.source.v1` constants in `versions.py`. Also `token_mechanism`, `read_mode` and `retention` (text) |
| `licence_statement` | `source_fact` and `project_interpretation`, as separate texts |
| `permissions` | `local_processing`, `annotation`, `training`, `derived_weights` and `evaluation`, plus `redistribution` with sub-items `original_imagery`, `annotations`, `model_weights`, `metrics` and `sas_tokens`. Each entry is `{status, basis, evidence[], note}`. `sas_tokens` must be `not_allowed` |
| `attribution` | `credit_requested` (verbatim credit), `credit_evidence` (an evidence id), and `display_string`, which must equal `cv.source.v1` §8 |
| `restrictions`, `residual_uncertainties` | Non-empty lists of text |
| `host_terms_reviewed` | `terms_url`, `title`, `last_updated`, `status` = `"preview_service_accepted_with_risk"`, and `limitations` (a non-empty list) |
| `decision` | `"accepted"`. Any other value means NAIP is not admitted |
| `date` | ISO date of the decision |
| `evidence` | A non-empty list of `{id, source, url, quote, retrieved, sha256, hash_note}`. `sha256` is 64 lower-case hex digits of the bytes retrieved, or `null` only when `hash_note` begins `unavailable:` |

**URLs** (evidence and terms) must be https with a host. They may not carry credentials, a query string or a fragment, and may not point at a `*.blob.core.windows.net` host.

**Secrets.** Anything in the record that looks like a SAS token, a signed URL, an account key or a bearer token refuses the record (S-L5).

## 3. Fail closed

`require_licence_admission(root)` reads `root/licence_admission.json` in the dataset root (outside git). It refuses with `licence_not_admitted` in any of these cases:
- the file is missing;
- the file is not JSON;
- any rule in §2 fails, including the retired pre-v1 format.

`acquire`, `check` and `build` call it before any network access or pixel read for a `usda_naip` tile. The dataset manifest embeds the record and its canonical sha256.

To admit NAIP to a dataset root, copy `docs/cv/naip-licence-admission.v1.json` there as `licence_admission.json`. A different decision needs a new record. A different schema needs a new version.

## 4. Evidence provenance: what can and cannot be re-verified

The repository has no mechanism for retaining third-party source documents. The artifact store (ADR-018) holds analysis outputs, and fixture provenance sidecars (ADR-023) cover raster fixtures. Neither is used for web pages, and none were added for this. So, for each source, the record keeps:
- the URL;
- the retrieval date;
- the verbatim quote;
- the SHA-256 of the bytes retrieved, or an explicit `unavailable:` reason.

**The source bytes themselves are not retained.** A hash identifies what was read on the retrieval date. It cannot be re-verified from the repository, and re-retrieving a URL may return different bytes. The record states this in each `hash_note` and in `residual_uncertainties`.

## 5. Authorization basis

The record carries no name, signature or legal authorisation, and the validator does not check identity. The 2026-12-12 record was written at the owner's written direction, given in the S-L1 instruction headed "HUMAN OWNER DECISIONS — FREEZE THESE", which listed each permission. It becomes attributable to a person through the owner's own git commit that adds it.

## 6. The 2026-12-12 owner decision (summary of the record)

| Operation | Status | Basis |
|---|---|---|
| Local processing | `allowed` | Source fact |
| Annotation | `allowed` | Source fact |
| Training | `allowed_by_project_interpretation` | Project interpretation. USDA does not mention training |
| Derived weights | `allowed_by_project_interpretation` | Project interpretation. USDA does not mention model weights |
| Evaluation and published metrics | `allowed` | Source fact, under cv.eval.v2 |
| Redistribution of original imagery and windows | `not_allowed_by_project_policy` | Aether policy (ADR-023), not a rights-holder prohibition |
| Redistribution of Aether annotations, weights and metrics | `allowed_by_project_policy` | With USDA credit, subject to later-found restrictions |
| SAS tokens | `not_allowed` | Planetary Computer terms; S-L5 |

- **Credit requested by USDA:** "Farm Production and Conservation Business Center (FPAC-BC) Geospatial Enterprise Operations (GEO) Branch". The `cv.source.v1` §8 display string is unchanged.
- **Planetary Computer status:** accepted as a Preview service with risk.
- **Residual uncertainties:** listed in the record. They include Esri's role as processor, on which the record claims nothing, and the STAC `proprietary` field.
