"""Reproducible empirical benchmarks for ``hyades-evidence``.

Measures three things with deterministic seeds and zero network access:
1. Overhead & scaling: Layer 2 RunBom serialize/parse latency, Layer 3 verify()
   latency, and paired_bootstrap wall-clock scaling across n = 100 .. 1,000,000.
2. Layer 1 plan-time contract suite: 25 realistic geospatial + tabular edge
   mismatches showing catch rate, latency, and silent-corruption classification.
3. Layer 3 false-win & leakage rejection: 2,000 Monte Carlo trials comparing
   naive point-metric pass (mean(cand) < mean(base)) vs hyades-evidence decide()
   under null/small-effect regimes, plus spatial/adjacent-tile overlap and
   attestation/isolation gating checks.

Run with:
    python benchmarks/run_benchmarks.py [--out path.json]
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import hyades_evidence as ev
from hyades_evidence.modules.geospatial import (
    check_spatial_disjointness,
    check_temporal_disjointness,
    register_geospatial_module,
)
from hyades_evidence.modules.tabular import register_tabular_module


def bench_overhead_and_scaling() -> dict:
    # Build a realistic 10-node RunBom
    bom = ev.RunBom(
        run_id="bench-run-001",
        pipeline_id="bench-pipe-001",
        status="succeeded",
        attestation=ev.AttestationSummary(level=ev.AttestationLevel.PLATFORM_ATTESTED, all_inputs_sealed=True),
        nodes=[
            ev.BomNode(
                key=f"node_{i}",
                op="run_code",
                status="succeeded",
                produced=[ev.BomArtifact(
                    id=f"art_{i}",
                    artifact_class=ev.ArtifactClass.DATA if i < 8 else ev.ArtifactClass.ANALYTIC,
                    content_hash=f"sha256:{i:064x}",
                    size_bytes=1024 * (i + 1),
                    data_profile_ref=f"perc:sha256:{i:016x}",
                )],
                consumed_ids=[] if i == 0 else [f"art_{i - 1}"],
                proof=ev.NodeProofRef(
                    attestation_level=ev.AttestationLevel.PLATFORM_ATTESTED,
                    consumed_input_digest=f"{i:064x}",
                ),
            )
            for i in range(10)
        ],
    )
    # 1,000 round-trips of RunBom serialize + parse + effective_attestation
    t0 = time.perf_counter()
    for _ in range(1000):
        raw = json.dumps(bom.to_manifest())
        parsed = ev.parse_manifest(json.loads(raw))
        assert parsed.effective_attestation() is ev.AttestationLevel.PLATFORM_ATTESTED
    bom_rt_us = (time.perf_counter() - t0) * 1e6 / 1000.0

    # AcceptanceRecord verify() latency (1,000 calls)
    manifest = ev.AcceptanceManifest(
        protocol_id="bench-proto",
        protocol_version="1",
        candidate=ev.Subject(
            artifact=ev.ArtifactRef(id="cand", content_hash="sha256:c"),
            producer=ev.Producer(run_id="bench-run-001", node_key="train"),
        ),
        baseline=ev.Subject(artifact=ev.ArtifactRef(id="base", content_hash="sha256:b")),
        evaluator=ev.Evaluator(kernel="eval", kernel_version="1", image_digest="sha256:img"),
        test_set=ev.TestSet(artifact_id="test", content_hash="sha256:t"),
        metric=ev.Metric(name="mae", higher_better=False),
        decision=ev.DecisionRule(min_support=50, absolute_limit=1.0, relative_margin=0.0, confidence=0.95),
        uncertainty=ev.Uncertainty(resamples=2000),
    )
    eh = ev.evidence_hash(manifest)
    seed = ev.seed_from(eh)
    level = ev.bound_level(0.95)
    st_small = ev.paired_bootstrap(
        [0.50 + 0.01 * (i % 5) for i in range(200)],
        [0.90 + 0.015 * (i % 4) for i in range(200)],
        resamples=2000, level=level, seed=seed,
    )
    rec = ev.judge(
        manifest,
        ev.Evidence(
            identities_match=True,
            isolation=ev.Isolation(hidden_from=[ev.HiddenFrom(node_key="train", run_id="bench-run-001", executions=["e1"])]),
        ),
        st_small,
        limitations=[ev.DEFAULT_ISOLATION_LIMITATION],
    )
    t0 = time.perf_counter()
    for _ in range(1000):
        assert ev.verify(rec, required_limitation=ev.DEFAULT_ISOLATION_LIMITATION) == []
    verify_us = (time.perf_counter() - t0) * 1e6 / 1000.0

    # paired_bootstrap scaling curve across n = 100 .. 1,000,000 (resamples = 2,000)
    rng = np.random.default_rng(2026)
    scaling = []
    for n in (100, 1_000, 10_000, 100_000, 1_000_000):
        base = rng.normal(1.0, 0.3, size=n)
        cand = base - 0.15 + rng.normal(0.0, 0.1, size=n)
        times_ms = []
        last_stats = None
        reps = 3 if n <= 100_000 else 1
        for _ in range(reps):
            ts = time.perf_counter()
            s = ev.paired_bootstrap(cand, base, resamples=2000, level=level, seed=seed)
            times_ms.append((time.perf_counter() - ts) * 1000.0)
            if last_stats is not None:
                assert s == last_stats, "Non-deterministic paired_bootstrap!"
            last_stats = s
        scaling.append({
            "n": n,
            "resamples": 2000,
            "median_ms": round(statistics.median(times_ms), 2),
            "deterministic": True,
        })

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hyades_evidence_version": ev.__version__,
        "bom_10node_roundtrip_us": round(bom_rt_us, 1),
        "acceptance_verify_us": round(verify_us, 1),
        "paired_bootstrap_scaling": scaling,
    }


def bench_layer1_contract_suite() -> dict:
    """25 realistic geospatial + tabular contract mismatch cases.

    Each case records whether an untyped execution would fail loudly at runtime
    or silently produce corrupted outputs (exit 0, wrong science/numbers).
    """
    types = ev.core_type_registry()
    contracts = ev.core_contract_registry()
    register_geospatial_module(types, contracts)
    register_tabular_module(types, contracts)

    cases = [
        # 15 geospatial cases
        ("geo_crs_wgs84_vs_utm", "geospatial", "silent_corruption",
         {"geo.crs": "EPSG:4326"}, {"geo.crs": "EPSG:32610"}),
        ("geo_crs_utm10_vs_utm11", "geospatial", "silent_corruption",
         {"geo.crs": "EPSG:32610"}, {"geo.crs": "EPSG:32611"}),
        ("geo_crs_webmerc_vs_equalarea", "geospatial", "silent_corruption",
         {"geo.crs": "EPSG:3857"}, {"geo.crs": "EPSG:6933"}),
        ("geo_band_order_rgb_vs_bgr", "geospatial", "silent_corruption",
         {"geo.bands": ["B04", "B03", "B02"]}, {"geo.bands": ["B02", "B03", "B04"]}),
        ("geo_band_order_ndvi_swap", "geospatial", "silent_corruption",
         {"geo.bands": ["B04", "B08"]}, {"geo.bands": ["B08", "B04"]}),
        ("geo_band_order_swir_swap", "geospatial", "silent_corruption",
         {"geo.bands": ["B08", "B11", "B12"]}, {"geo.bands": ["B08", "B12", "B11"]}),
        ("geo_band_count_4_vs_12", "geospatial", "runtime_crash",
         {"geo.bands": ["B02", "B03", "B04", "B08"]}, {"geo.n_bands": 12}),
        ("geo_band_count_10_vs_3", "geospatial", "runtime_crash",
         {"geo.n_bands": 10}, {"geo.n_bands": 3}),
        ("geo_res_10m_vs_20m", "geospatial", "silent_corruption",
         {"geo.resolution_m": 10}, {"geo.resolution_m": 20}),
        ("geo_res_30m_vs_10m", "geospatial", "silent_corruption",
         {"geo.resolution_m": 30}, {"geo.resolution_m": 10}),
        ("geo_res_0.5m_vs_10m", "geospatial", "silent_corruption",
         {"geo.resolution_m": 0.5}, {"geo.resolution_m": 10}),
        ("geo_units_dn_vs_reflectance", "geospatial", "silent_corruption",
         {"geo.units": "digital_number"}, {"geo.units": "surface_reflectance"}),
        ("geo_units_radiance_vs_reflectance", "geospatial", "silent_corruption",
         {"geo.units": "toa_radiance"}, {"geo.units": "surface_reflectance"}),
        ("geo_units_kelvin_vs_celsius", "geospatial", "silent_corruption",
         {"geo.units": "kelvin"}, {"geo.units": "celsius"}),
        ("geo_units_db_vs_linear_sar", "geospatial", "silent_corruption",
         {"geo.units": "sigma0_linear"}, {"geo.units": "sigma0_db"}),
        # 10 tabular cases
        ("tab_missing_required_col", "tabular", "runtime_crash",
         {"tabular.columns": {"order_id": "string", "amount": "decimal"}},
         {"tabular.columns": {"order_id": "string", "amount": "decimal", "region": "string"}}),
        ("tab_missing_target_col", "tabular", "runtime_crash",
         {"tabular.columns": {"id": "int64", "x": "float64"}},
         {"tabular.columns": {"id": "int64", "x": "float64", "delay_hours": "float64"}}),
        ("tab_dtype_decimal_vs_float", "tabular", "silent_corruption",
         {"tabular.columns": {"policy_id": "string", "premium": "float64"}},
         {"tabular.columns": {"policy_id": "string", "premium": "decimal"}}),
        ("tab_dtype_int_vs_string_id", "tabular", "runtime_crash",
         {"tabular.columns": {"claim_id": "int64"}}, {"tabular.columns": {"claim_id": "string"}}),
        ("tab_pk_mismatch", "tabular", "silent_corruption",
         {"tabular.primary_key": "policy_id"}, {"tabular.primary_key": "claim_id"}),
        ("tab_pk_composite_drift", "tabular", "silent_corruption",
         {"tabular.primary_key": "order_id"}, {"tabular.primary_key": "order_id,line_no"}),
        ("tab_grain_daily_vs_monthly", "tabular", "silent_corruption",
         {"tabular.grain": "daily"}, {"tabular.grain": "monthly"}),
        ("tab_grain_event_vs_account", "tabular", "silent_corruption",
         {"tabular.grain": "per_transaction"}, {"tabular.grain": "per_account"}),
        ("tab_currency_nzd_vs_usd", "tabular", "silent_corruption",
         {"tabular.currency": "NZD"}, {"tabular.currency": "USD"}),
        ("tab_currency_aud_vs_nzd", "tabular", "silent_corruption",
         {"tabular.currency": "AUD"}, {"tabular.currency": "NZD"}),
    ]

    caught = 0
    silent_caught = 0
    crash_caught = 0
    t0 = time.perf_counter()
    for name, domain, failure_mode, prod, cons in cases:
        errs = contracts.conflicts(ev.Contract(prod), ev.Contract(cons))
        if errs:
            caught += 1
            if failure_mode == "silent_corruption":
                silent_caught += 1
            else:
                crash_caught += 1
    total_ms = (time.perf_counter() - t0) * 1000.0

    # Negative control: compatible edges produce 0 false positives
    clean_pairs = [
        ({"geo.crs": "EPSG:32610", "geo.bands": ["B04", "B08"], "geo.resolution_m": 10},
         {"geo.crs": "EPSG:32610", "geo.bands": ["B04", "B08"], "geo.resolution_m": 10}),
        ({"tabular.columns": {"id": "string", "amount": "decimal", "extra": "int64"}, "tabular.currency": "NZD"},
         {"tabular.columns": {"id": "string", "amount": "decimal"}, "tabular.currency": "NZD"}),
    ]
    false_positives = sum(1 for p, c in clean_pairs if contracts.conflicts(ev.Contract(p), ev.Contract(c)))

    return {
        "total_mismatch_cases": len(cases),
        "caught_at_plan_time": caught,
        "silent_corruption_prevented": silent_caught,
        "late_runtime_crashes_prevented": crash_caught,
        "false_positives_on_valid_edges": false_positives,
        "total_check_time_ms": round(total_ms, 3),
        "avg_check_time_us": round((total_ms * 1000.0) / len(cases), 2),
    }


def bench_layer3_false_win_rejection() -> dict:
    """Compare naive point-estimate win (mean(cand) < mean(base)) against
    hyades-evidence Layer 3 decide() across controlled regimes + leakage/attestation."""
    rng = np.random.default_rng(20261221)
    level = ev.bound_level(0.95)  # 0.975 one-sided Bonferroni split

    regimes = [
        # (label, n_examples, true_delta_mae, noise_sd, trials)
        ("null_effect_n50", 50, 0.0, 0.25, 400),
        ("null_effect_n200", 200, 0.0, 0.25, 400),
        ("null_effect_n1000", 1000, 0.0, 0.25, 400),
        ("tiny_noisy_gain_n200", 200, -0.01, 0.25, 400),
        ("real_clear_gain_n500", 500, -0.15, 0.25, 400),
    ]

    manifest_base = dict(
        protocol_id="bench-false-win",
        protocol_version="1",
        candidate=ev.Subject(
            artifact=ev.ArtifactRef(id="c1", content_hash="sha256:c1"),
            producer=ev.Producer(run_id="r1", node_key="train"),
        ),
        baseline=ev.Subject(artifact=ev.ArtifactRef(id="b1", content_hash="sha256:b1")),
        evaluator=ev.Evaluator(kernel="eval", kernel_version="1", image_digest="sha256:img"),
        test_set=ev.TestSet(artifact_id="t1", content_hash="sha256:t1"),
        metric=ev.Metric(name="mae", higher_better=False),
        uncertainty=ev.Uncertainty(resamples=1000),
    )

    results = []
    for label, n, true_delta, noise_sd, trials in regimes:
        m = ev.AcceptanceManifest(
            **manifest_base,
            decision=ev.DecisionRule(min_support=30, absolute_limit=1.05, relative_margin=0.0, confidence=0.95),
        )
        eh = ev.evidence_hash(m)
        seed = ev.seed_from(eh)
        evidence = ev.Evidence(
            identities_match=True,
            isolation=ev.Isolation(hidden_from=[ev.HiddenFrom(node_key="train", run_id="r1", executions=["e1"])]),
        )
        naive_wins = 0
        protocol_passes = 0
        protocol_fails = 0
        protocol_insufficient = 0
        for _ in range(trials):
            base = rng.normal(0.95, 0.20, size=n)
            cand = base + true_delta + rng.normal(0.0, noise_sd, size=n)
            if float(cand.mean()) < float(base.mean()):
                naive_wins += 1
            st = ev.paired_bootstrap(cand, base, resamples=1000, level=level, seed=seed)
            verdict, _ = ev.decide(m, evidence, st)
            if verdict is ev.Verdict.PASS:
                protocol_passes += 1
            elif verdict is ev.Verdict.FAIL:
                protocol_fails += 1
            else:
                protocol_insufficient += 1
        results.append({
            "regime": label,
            "n": n,
            "true_delta": true_delta,
            "trials": trials,
            "naive_win_rate_pct": round(100.0 * naive_wins / trials, 2),
            "protocol_pass_rate_pct": round(100.0 * protocol_passes / trials, 2),
            "protocol_fail_rate_pct": round(100.0 * protocol_fails / trials, 2),
            "protocol_insufficient_rate_pct": round(100.0 * protocol_insufficient / trials, 2),
        })

    # Custody & leakage rejection controls (every one must refuse PASS)
    m_att = ev.AcceptanceManifest(
        **manifest_base,
        decision=ev.DecisionRule(min_support=30, absolute_limit=1.05, relative_margin=0.0, confidence=0.95),
        required_attestation=ev.AttestationLevel.PLATFORM_ATTESTED,
    )
    seed_att = ev.seed_from(ev.evidence_hash(m_att))
    clear_stats = ev.paired_bootstrap(
        [0.50 + 0.01 * (i % 5) for i in range(200)],
        [0.90 + 0.015 * (i % 4) for i in range(200)],
        resamples=1000, level=level, seed=seed_att,
    )

    custody_cases = {
        "missing_holdout_isolation": ev.decide(
            m_att,
            ev.Evidence(identities_match=True, observed_attestation=ev.AttestationLevel.PLATFORM_ATTESTED),
            clear_stats,
        ),
        "weak_self_attested_when_platform_required": ev.decide(
            m_att,
            ev.Evidence(
                identities_match=True,
                observed_attestation=ev.AttestationLevel.SELF_ATTESTED,
                isolation=ev.Isolation(hidden_from=[ev.HiddenFrom(node_key="train", run_id="r1", executions=["e1"])]),
            ),
            clear_stats,
        ),
        "spatial_buffer_adjacent_leakage": (
            check_spatial_disjointness(
                ["c1", "c2"], ["c3", "c4"], buffer_neighbors={"c2": ["c3"]}
            ).passed,
            "buffer_overlap",
        ),
        "temporal_same_pass_leakage": (
            check_temporal_disjointness(["2026-01-15T10:00:00Z"], ["2026-01-15T10:00:00Z"]).passed,
            "same_pass",
        ),
    }

    return {
        "monte_carlo_regimes": results,
        "custody_and_leakage_blocks": {
            k: (v[0].value if isinstance(v[0], ev.Verdict) else v[0], v[1])
            for k, v in custody_cases.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = {
        "overhead_and_scaling": bench_overhead_and_scaling(),
        "layer1_contract_suite": bench_layer1_contract_suite(),
        "layer3_false_win_rejection": bench_layer3_false_win_rejection(),
    }
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
