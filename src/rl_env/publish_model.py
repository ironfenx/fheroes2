"""Publish an explicitly selected archive only after a full regression gate passes."""
import argparse
import json
from pathlib import Path
import shutil

import torch

from release_gate import validate_release_evidence
from train_curriculum import EXE, BattleBatchMaskablePPO, sha256
from train_ppo import validate_model_spaces
from vt2_observation import OBS_SCHEMA, SPELL_OBS_SCHEMA, SPELL_OBS_DIM


def check_evidence(path, source, baseline, executable):
    evidence = json.loads(path.read_text(encoding="utf-8"))
    if evidence.get("kind") != "paired_engine_evaluation" or evidence.get("status") != "complete":
        raise ValueError("Completed real-engine evidence is required")
    if evidence.get("profile") != "hero_power20_default3spells":
        raise ValueError("Publishing requires the hero benchmark; a no-hero regression alone is insufficient")
    if evidence.get("baseline_engine_sha256") != sha256(executable):
        raise ValueError("Release comparisons must use the same engine for baseline and candidate")
    validate_release_evidence(evidence, sha256(source), sha256(executable), sha256(baseline))
    artifacts = evidence.get("artifacts", [])
    if len(artifacts) < evidence["banks"] * 5:
        raise ValueError("Missing raw evaluation artifacts")
    for artifact in artifacts:
        file = (path.parent / artifact["path"]).resolve()
        if not file.is_relative_to(path.parent.resolve()) or sha256(file) != artifact["sha256"]:
            raise ValueError("Raw evaluation artifact missing, outside run directory or changed")
    return evidence


def publish(source, baseline, evidence_path, destination, executable=EXE, notes=""):
    destination = destination.with_suffix(".zip")
    metadata = destination.with_suffix(".metadata.json")
    if destination.exists() or metadata.exists():
        raise FileExistsError("Refusing to overwrite an existing archive or metadata")
    check_evidence(evidence_path, source, baseline, executable)
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    validate_model_spaces(model)
    if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
        raise ValueError("Non-finite policy parameters")
    meta = dict(schema_version=SPELL_OBS_SCHEMA if model.observation_space.shape == (SPELL_OBS_DIM,) else OBS_SCHEMA,
        obs_dim=model.observation_space.shape[0], max_actions=256, policy=type(model.policy).__name__,
        source=str(source.resolve()), source_sha256=sha256(source), baseline_sha256=sha256(baseline),
        engine_sha256=sha256(executable), release_evidence=str(evidence_path.resolve()),
        release_evidence_sha256=sha256(evidence_path), regression_gate="passed", notes=notes,
        acceptance_scope="paired multi-bank engineering regression; not full-game generalization acceptance")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against a second publisher racing this process.
    with destination.open("xb") as out, source.open("rb") as incoming:
        shutil.copyfileobj(incoming, out)
    with metadata.open("x", encoding="utf-8") as out:
        json.dump(meta, out, ensure_ascii=False, indent=2)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=EXE)
    parser.add_argument("--notes", default="")
    args = parser.parse_args()
    publish(args.source, args.baseline, args.evidence, args.destination, args.engine, args.notes)
    print(f"Published {args.destination}")
