"""Shared training and release guards; no weights or metadata are written here."""
import math

BENCHMARK_ARMIES = {
    "swordsmen_archers": ((6, 12), (2, 12)),
    "swordsmen_peasants": ((6, 12), (1, 12)),
    "three_stack": ((6, 10), (2, 10), (4, 10)),
    "four_stack": ((6, 8), (2, 8), (4, 8), (6, 8)),
}


def require_training_mix(model, scenes):
    global_prefixes = ("mlp_extractor.scorer_attack.", "mlp_extractor.scorer_spell",
                       "mlp_extractor.mechanisms.", "mlp_extractor.router.")
    if not any(p.requires_grad and name.startswith(global_prefixes) for name, p in model.policy.named_parameters()):
        return
    # Count actual army compositions, not labels that could rename the same scenario.
    families = {tuple(tuple(sorted(t["monster"] for t in scene[side]))
                      for side in ("attacker", "defender")) for scene in scenes}
    if len(families) < 3:
        raise ValueError("Global heads require >=3 distinct army families in every update; mix old and new scenarios")


def validate_release_evidence(evidence, candidate_sha256, engine_sha256, baseline_sha256=None):
    """Require full paired, multi-bank evidence tied to the exact model and executable."""
    if evidence.get("candidate_sha256") != candidate_sha256 or evidence.get("engine_sha256") != engine_sha256:
        raise ValueError("Release evidence does not match candidate/engine SHA256")
    if baseline_sha256 is not None and evidence.get("baseline_sha256") != baseline_sha256:
        raise ValueError("Release evidence does not match baseline SHA256")
    banks = evidence.get("banks", 3)
    if not isinstance(banks, int) or banks < 3:
        raise ValueError("Release requires >=3 independent banks")
    expected = {(family, side, bank) for family in BENCHMARK_ARMIES
                for side in ("attacker", "defender") for bank in range(banks)}
    rows = evidence.get("cells", [])
    keys = [(r["family"], r["side"], r["bank"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Release requires all 8 benchmark cells x 3 banks, without duplicates")
    for row in rows:
        if row.get("battles", 0) < 16 or not row.get("paired_seeds") or row.get("protocol_errors") != 0:
            raise ValueError("Incomplete/unpaired release cell or protocol errors")
        numbers = [row[k] for k in ("candidate", "baseline", "rule")]
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in numbers):
            raise ValueError("Invalid release win rate")
    for family, side in {(f, s) for f, s, _ in expected}:
        cells = [r for r in rows if (r["family"], r["side"]) == (family, side)]
        n = sum(r["battles"] for r in cells)
        change = sum((r["candidate"] - r["baseline"]) * r["battles"] for r in cells) / n
        if change < -0.10 - 1e-9:
            raise ValueError(f"Release blocked: {family}/{side} regressed {change:+.3f}")
    return True
