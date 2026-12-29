# blz-evidence

Pure-Python evidence protocol with **zero runtime dependencies** (optional `[bootstrap]` extra for vectorised `paired_bootstrap`).

Three composable layers:

1. **Layer 1 — Vocabulary and edge contracts (`types`, `contract`, `modules`)**: Domain-neutral core artifact types (`table`, `dataset`, `document`, `media`, `code`, `model`, `weights`, `metric`, `analytic`, `result`, `deliverable`, `data_description`) with pluggable `TypeRegistry` and `ContractRegistry`. Built-in modules register `geo.*`, `tabular.*`, and `video.*` rules without hardcoding domains in core.
2. **Layer 2 — Execution and custody proof (`proof`, `bom`)**: Tamper-evident `RunBom` linking produced/consumed artifacts, `data_profile_ref`, runtime facts, provenance, and a fail-closed `AttestationLevel` lattice (`platform_attested > self_attested > unattested`). Non-executed passthrough pointer nodes (`executed=False`) are excluded from the attestation meet; any unproved executed node fails closed to `unattested`.
3. **Layer 3 — Generalized evaluation and acceptance (`acceptance`, `evaluation`, `comparison`)**: Frozen manifests (`evidence_hash`), deterministic SplitMix64 `paired_bootstrap` statistical comparisons, non-ML deterministic `rule_and_invariant` checks (including `check_spatial_disjointness` and `check_temporal_disjointness` for geospatial splits), deterministic numeric/tabular tolerance checks (`compare_numeric_records`, `compare_tabular_text`), multi-sample distinct-seed agreement (`check_multi_sample_agreement`), `generalisation_swap` with `RewardAuthority` gating (`verified > human > advisory_llm`), and `human_critique` under one three-valued `Verdict` (`PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`) with offline `verify()`.

## Install

```bash
pip install blz-evidence            # zero runtime dependencies
pip install 'blz-evidence[bootstrap]'  # adds numpy for paired_bootstrap
```

## Quick example

```python
import blz_evidence as ev
from blz_evidence.modules.tabular import register_tabular_module

# Layer 1: catch silent grain or currency drift before compute starts
types = ev.core_type_registry()
contracts = ev.core_contract_registry()
register_tabular_module(types, contracts)

producer = ev.Contract({"tabular.grain": "order_line", "tabular.currency": "NZD"})
consumer = ev.Contract({"tabular.grain": "order", "tabular.currency": "USD"})
print(contracts.conflicts(producer, consumer))
# ["tabular.grain: producer 'order_line' != consumer 'order'", "tabular.currency: producer 'NZD' != consumer 'USD'"]

# Layer 3: freeze rules before the run and grade any domain invariant
manifest = ev.EvaluationManifest(
    protocol_id="holdout-entity-guard",
    protocol_version="1",
    protocol_kind=ev.ProtocolKind.RULE_AND_INVARIANT,
    subject=ev.ArtifactRef(id="model-v2", content_hash="sha256:abc123"),
    required_attestation=ev.AttestationLevel.SELF_ATTESTED,
    rule_checks=[
        ev.RuleCheckSpec(check_id="split.customer_disjoint", kind="invariant", min_support=500),
    ],
)
record = ev.judge_evaluation(
    manifest,
    ev.EvaluationEvidence(
        identities_match=True,
        observed_attestation=ev.AttestationLevel.SELF_ATTESTED,
        rule_outcomes=[
            ev.RuleCheckOutcome(check_id="split.customer_disjoint", passed=True, support_n=967),
        ],
    ),
)
assert record.verdict is ev.Verdict.PASS
assert ev.verify_evaluation(record) == []
```

## Threat model and limits

See [`THREAT_MODEL.md`](https://github.com/hyades-space/blz-evidence/blob/main/THREAT_MODEL.md) (also bundled in the source distribution) for what a verified record guarantees, how `unattested`, `self_attested`, and `platform_attested` differ, what stays trusted, and what remains outside the protocol's scope.

## License

Apache-2.0. Maintained by the BlazerOps team (`contact@hyades.space`).
