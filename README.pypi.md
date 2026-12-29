# blazerops-evidence

Pure-Python evidence protocol with **zero runtime dependencies** (optional `[bootstrap]` extra for vectorised `paired_bootstrap`).

Three composable layers:

1. **Layer 1 — Vocabulary and edge contracts (`types`, `contract`, `modules`)**: Domain-neutral core artifact types (`table`, `dataset`, `document`, `media`, `code`, `model`, `weights`, `metric`, `analytic`, `result`, `deliverable`, `data_description`) with pluggable `TypeRegistry` and `ContractRegistry`. Built-in modules register `geo.*`, `tabular.*`, and `video.*` rules without hardcoding domains in core.
2. **Layer 2 — Execution and custody proof (`proof`, `bom`)**: Tamper-evident `RunBom` linking produced/consumed artifacts, `data_profile_ref`, runtime facts, provenance, and a fail-closed `AttestationLevel` lattice (`platform_attested > self_attested > unattested`). Non-executed passthrough pointer nodes (`executed=False`) are excluded from the attestation meet; any unproved executed node fails closed to `unattested`.
3. **Layer 3 — Generalized evaluation and acceptance (`acceptance`, `evaluation`)**: Frozen manifests (`evidence_hash`), deterministic SplitMix64 `paired_bootstrap` statistical comparisons, non-ML deterministic `rule_and_invariant` checks (including `check_spatial_disjointness` and `check_temporal_disjointness` for geospatial splits), `generalisation_swap`, and `human_critique` under one three-valued `Verdict` (`PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`) with offline `verify()`.

## Install

```bash
pip install blazerops-evidence            # zero runtime dependencies
pip install 'blazerops-evidence[bootstrap]'  # adds numpy for paired_bootstrap
```

## Quick example

```python
import blazerops_evidence as ev
from blazerops_evidence.modules.geospatial import (
    check_spatial_disjointness,
    check_temporal_disjointness,
    register_geospatial_module,
)

# Layer 1: catch CRS / band-order mismatches before compute starts
types = ev.core_type_registry()
contracts = ev.core_contract_registry()
register_geospatial_module(types, contracts)

producer = ev.Contract({"geo.crs": "EPSG:4326", "geo.bands": ["B04", "B08"], "geo.resolution_m": 10})
consumer = ev.Contract({"geo.crs": "EPSG:32610", "geo.bands": ["B08", "B04"], "geo.resolution_m": 10})
print(contracts.conflicts(producer, consumer))
# ['band order/names: [\'B04\', \'B08\'] != [\'B08\', \'B04\']', 'CRS: producer EPSG:4326 != consumer EPSG:32610']

# Layer 3: verify spatial & temporal split disjointness under a frozen manifest
manifest = ev.EvaluationManifest(
    protocol_id="my-app-split-guard",
    protocol_version="1",
    protocol_kind=ev.ProtocolKind.RULE_AND_INVARIANT,
    subject=ev.ArtifactRef(id="model-v2", content_hash="sha256:abc123"),
    required_attestation=ev.AttestationLevel.SELF_ATTESTED,
    rule_checks=[
        ev.RuleCheckSpec(check_id="geo.spatial_disjointness", kind="invariant", min_support=2),
        ev.RuleCheckSpec(check_id="geo.temporal_disjointness", kind="invariant", min_support=2),
    ],
)
record = ev.judge_evaluation(
    manifest,
    ev.EvaluationEvidence(
        identities_match=True,
        observed_attestation=ev.AttestationLevel.SELF_ATTESTED,
        rule_outcomes=[
            check_spatial_disjointness(["cell-a", "cell-b"], ["cell-c", "cell-d"]),
            check_temporal_disjointness(["2026-01-10T00:00:00Z"], ["2026-02-01T00:00:00Z", "2026-02-05T00:00:00Z"]),
        ],
    ),
)
assert record.verdict is ev.Verdict.PASS
assert ev.verify_evaluation(record) == []
```

## Threat model and limits

See [`THREAT_MODEL.md`](https://github.com/hyades-space/hyades-evidence/blob/main/THREAT_MODEL.md) (also bundled in the source distribution) for what a verified record guarantees, how `unattested`, `self_attested`, and `platform_attested` differ, what stays trusted, and what remains outside the protocol's scope.

## License

Apache-2.0. Maintained by the BlazerOps team (`contact@hyades.space`).
