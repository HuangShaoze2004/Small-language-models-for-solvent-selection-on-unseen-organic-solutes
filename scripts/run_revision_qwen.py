#!/usr/bin/env python3
"""RTX 3090 QLoRA reruns and input controls for the Chemical Papers revision."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pandas as pd
from rdkit import Chem
import yaml

from solvent_select import consistency, llm
from solvent_select.data import pair_label
from solvent_select.evaluate import evaluate_queries
from solvent_select.retrieval import RetrievalIndex, canonical_smiles, public_query, stable_hash
from solvent_select.views import (
    filter_jsonl, read_query_metadata, select_train_ids, sha256_file, write_json,
)

SEEDS = (17, 42, 2026)
SUBSETS = ("full", "732")
CONFIG = Path("configs/llm_formal_rag.yaml")
PROTOCOL = Path("configs/revision_qwen.json")
BASE_DATA = Path("data/processed/sourceqa/measurements.parquet")
BASE_SPLIT = Path("data/splits/sourceqa/identity.csv")
BASE_VIEW = Path("data/views/sourceqa/identity")
SUBSET_ROOT = Path(".tmp/revision")
ROOT = Path("artifacts/runs_revision_qwen")
PILOT = ROOT / "validation_pilot"
CONTROL = ROOT / "control_inputs"


def input_assets(subset, seed):
    if subset == "full":
        return BASE_DATA, BASE_SPLIT, BASE_VIEW
    path = SUBSET_ROOT / f"identity_732_{seed}"
    return path / "measurements.parquet", path / "identity.csv", path


def run_root(subset, seed):
    return ROOT / f"identity_{subset}_{seed}"


def verify_original_input(path):
    expected = json.loads(Path("reproducibility/data_expected.json").read_text())["outputs"]
    if sha256_file(path) != expected[str(path)]:
        raise ValueError(f"Original scientific input failed hash verification: {path}")


def original_target_hash(partition):
    expected = json.loads(Path("reproducibility/data_expected.json").read_text())["outputs"]
    return expected[str(BASE_VIEW / f"{partition}_targets.jsonl")]


def restore_original_targets(partition):
    """Reconstruct only the requested partition by recorded candidate identity."""
    path = BASE_VIEW / f"{partition}_targets.jsonl"
    expected = original_target_hash(partition)
    if path.exists():
        if sha256_file(path) != expected:
            raise ValueError(f"Unexpected existing original view targets: {path}")
        return
    query_path = BASE_VIEW / f"{partition}_queries.jsonl"
    verify_original_input(query_path)
    verify_original_input(BASE_DATA)
    queries = llm.read_jsonl(query_path)
    llm.assert_partition(queries, partition)
    llm.validate_query_manifest(queries, BASE_SPLIT)
    solutes = sorted({query["solute_id"] for query in queries})
    measurements = pd.read_parquet(BASE_DATA, columns=["record_id", "logx"],
                                   filters=[("solute_id", "in", solutes)])
    values_by_record = dict(zip(measurements.record_id, measurements.logx, strict=True))
    if len(values_by_record) != len(measurements):
        raise ValueError("Duplicate records in original measurement file")
    handle = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False)
    candidate_path = Path(handle.name)
    try:
        with handle:
            for query in queries:
                values = {candidate["id"]: values_by_record[candidate["record_id"]]
                          for candidate in query["candidates"]}
                row = {"query_id": query["query_id"]}
                if query["task"] == "pair":
                    row["choice"] = pair_label(values["A"], values["B"])
                else:
                    row["ranking"] = sorted(values, key=lambda key: (-values[key], key))
                row["values"] = values
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        if sha256_file(candidate_path) != expected:
            raise ValueError(f"Reconstructed {partition} targets differ from original hash")
        try:
            os.link(candidate_path, path)
        except FileExistsError:
            if sha256_file(path) != expected:
                raise ValueError(f"Original view targets changed during reconstruction: {path}")
    finally:
        candidate_path.unlink()


def measurement_subset_view(seed):
    measurements, split, view = input_assets("732", seed)
    selected_path = view / "train_selection.json"
    if selected_path.is_file():
        selected = json.loads(selected_path.read_text())
        for path, expected in selected["inputs"].items():
            if sha256_file(path) != expected:
                raise ValueError(f"Training view input changed: {path}")
        for key in ("queries", "targets"):
            if sha256_file(view / f"train_{key}.jsonl") != selected[key]:
                raise ValueError(f"Training view {key} changed")
        return
    manifest = pd.read_csv(split, dtype={"solute_id": str})
    original = pd.read_csv(BASE_SPLIT, dtype={"solute_id": str})
    chosen = set(manifest.loc[manifest.split.eq("train"), "solute_id"])
    if len(chosen) != 732 or not chosen.issubset(original.loc[original.split.eq("train"), "solute_id"]):
        raise ValueError("The size control must select exactly 732 identity-training solutes")
    if set(manifest.loc[manifest.split.ne("train"), "solute_id"]) != set(
        original.loc[original.split.ne("train"), "solute_id"]
    ):
        raise ValueError("Size control changes the held-out identities")
    for part in ("val", "test"):
        llm.validate_query_manifest(llm.read_jsonl(BASE_VIEW / f"{part}_queries.jsonl"), split)
    sources = {
        "queries": Path("data/processed/sourceqa/identity/train_queries.jsonl"),
        "targets": Path("data/targets/sourceqa/identity/train.jsonl"),
    }
    for source in sources.values():
        verify_original_input(source)
    source_measurements = pd.read_parquet(BASE_DATA, columns=["record_id", "solute_id"])
    actual = pd.read_parquet(measurements, columns=["record_id", "solute_id"])
    if not chosen.issubset(actual.solute_id):
        raise ValueError("A selected training solute lacks measurements")
    allowed = chosen | set(original.loc[original.split.ne("train"), "solute_id"])
    if set(actual.record_id) != set(source_measurements.loc[source_measurements.solute_id.isin(allowed), "record_id"]):
        raise ValueError("Size-control measurements must preserve the selected and held-out records")
    metadata = [row for row in read_query_metadata(sources["queries"], "train") if row["solute_id"] in chosen]
    identifiers = select_train_ids(metadata)
    if len(identifiers) != 10000:
        raise ValueError("Size-control view must retain the same 10,000-question supervision budget")
    for key, source in sources.items():
        filter_jsonl(source, view / f"train_{key}.jsonl", identifiers)
    write_json(selected_path, {
        "solutes": len(chosen), "questions": len(identifiers),
        "inputs": {str(path): sha256_file(path) for path in (split, measurements, *sources.values())},
        **{key: sha256_file(view / f"train_{key}.jsonl") for key in sources},
    })


def invoke(module, arguments, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        subprocess.run([sys.executable, "-m", module, *map(str, arguments)],
                       stdout=handle, stderr=subprocess.STDOUT, check=True)


def train(seed, subset, *, pilot=False):
    restore_original_targets("train")
    restore_original_targets("val")
    if subset == "732":
        measurement_subset_view(seed)
    data, split, view = input_assets(subset, seed)
    run = PILOT if pilot else run_root(subset, seed)
    metadata_path = run / "adapter_run/run.json"
    training_config = yaml.safe_load(CONFIG.read_text())
    # Five validation checks still determine the best adapter, while the
    # controls receive equal supervision even if validation stops improving.
    training_config["early_stopping_patience"] = 6
    if pilot:
        training_config.update(max_steps=16, eval_steps=8, save_steps=8,
                               max_train_examples=256, max_val_examples=48)
    run.mkdir(parents=True, exist_ok=True)
    training_config_path = run / "training_config.json"
    if not training_config_path.exists():
        write_json(training_config_path, training_config)
    elif json.loads(training_config_path.read_text()) != training_config:
        raise ValueError(f"Training configuration changed: {training_config_path}")
    arguments = [
        "train", "--config", training_config_path, "--seed", seed, "--manifest", split, "--measurements", data,
        "--train-queries", view / "train_queries.jsonl", "--train-targets", view / "train_targets.jsonl",
        "--val-queries", BASE_VIEW / "val_queries.jsonl", "--val-targets", BASE_VIEW / "val_targets.jsonl",
        "--output", run / "adapter_run",
    ]
    if metadata_path.exists():
        record = json.loads(metadata_path.read_text())
        if record["status"] == "completed":
            return
        if llm.latest_complete_checkpoint(metadata_path.parent) is None:
            raise ValueError(f"Prior training attempt has no complete checkpoint: {metadata_path.parent}")
        arguments.extend(["--resume", "latest"])
    invoke("solvent_select.llm", arguments, run / "train.log")
    record = json.loads(metadata_path.read_text())
    if record["status"] != "completed":
        raise RuntimeError(f"Training did not complete: {metadata_path}")


def canonicalized(query, kind):
    result = copy.deepcopy(query)
    result["solute_smiles"] = canonical_smiles(query["solute_smiles"])
    for candidate in result["candidates"]:
        candidate["smiles"] = canonical_smiles(candidate["smiles"])
    result["candidates"].sort(key=lambda candidate: candidate["smiles"])
    mapping = {}
    for index, candidate in enumerate(result["candidates"]):
        label = "AB"[index] if query["task"] == "pair" else f"S{index}"
        mapping[label] = candidate["id"]
        candidate["id"] = label
    result["query_id"] = stable_hash(f"revision|{kind}|{query['query_id']}")[:24]
    return result, mapping


def randomized(query, bank, vote):
    result = copy.deepcopy(query)
    result["query_id"] = stable_hash(f"revision|{bank}|{vote}|{query['query_id']}")[:24]
    fields = [(result, "solute_smiles")]
    fields.extend((candidate, "smiles") for candidate in result["candidates"])
    changed = 0
    for index, (owner, field) in enumerate(fields):
        original = owner[field]
        key = f"{result['query_id']}|{index}"
        if canonical_smiles(original) != original:
            raise ValueError("The ensemble must start from the canonical benchmark query")
        variants = Chem.MolToRandomSmilesVect(Chem.MolFromSmiles(original), 1,
                                              randomSeed=consistency.stable_seed(key), isomericSmiles=True)
        owner[field] = variants[0]
        if canonical_smiles(owner[field]) != original:
            raise ValueError("Randomized SMILES changed molecular identity")
        changed += owner[field] != original
    return result, changed


def prepare_controls():
    receipt = CONTROL / "manifest.json"
    if receipt.exists():
        manifest = json.loads(receipt.read_text())
        if manifest["implementation_sha256"] != sha256_file(__file__):
            raise ValueError("Control implementation changed after input preparation")
        for path, expected in manifest["files"].items():
            if sha256_file(path) != expected:
                raise ValueError(f"Control input changed: {path}")
        return
    test_path = BASE_VIEW / "test_queries.jsonl"
    for source in (test_path, BASE_DATA, BASE_SPLIT):
        verify_original_input(source)
    cohort = CONTROL / "consistency"
    if not (cohort / "manifest.json").exists():
        consistency.build(test_path, BASE_SPLIT, cohort, limit=512)
    base = consistency.read(cohort / "base_queries.jsonl")
    raw_transforms = consistency.read(cohort / "transformed_queries.jsonl")
    raw_mappings = consistency.read(cohort / "mapping.jsonl")
    all_queries = consistency.read(test_path)
    canonical, canonical_map, ensemble_map = [], [], []
    for query in all_queries:
        row, mapping = canonicalized(query, "canonical")
        canonical.append(row)
        canonical_map.append({"query_id": row["query_id"], "original_query_id": query["query_id"],
                              "candidate_to_original": mapping})
    variants = raw_transforms.copy()
    for query in base:
        for bank in ("first", "second"):
            for vote in range(5):
                row, changes = randomized(query, bank, vote)
                variants.append(row)
                ensemble_map.append({"query_id": row["query_id"], "original_query_id": query["query_id"],
                                     "bank": bank, "vote": vote, "changed_fields": changes,
                                     "fields": 1 + len(query["candidates"])})
    files = {
        "canonical_queries.jsonl": canonical, "canonical_mapping.jsonl": canonical_map,
        "variant_queries.jsonl": variants, "ensemble_mapping.jsonl": ensemble_map,
    }
    for name, rows in files.items():
        consistency.write_rows(CONTROL / name, rows)
    tokenizer = llm._tokenizer(llm.load_config(CONFIG))
    config = llm.load_config(CONFIG, retrieval_mode="condition")
    index = RetrievalIndex.from_files(BASE_DATA, BASE_SPLIT)
    full_canonical = {row["original_query_id"]: q for row, q in zip(canonical_map, canonical, strict=True)}
    audited = []
    for raw, mapping in zip(raw_transforms, raw_mappings, strict=True):
        original = full_canonical[mapping["original_query_id"]]
        normalized, _ = canonicalized(raw, "audit")
        if public_query(original) != public_query(normalized):
            raise ValueError("Canonical preprocessing failed to normalize a representation/ordering variant")
        first, second = [llm._inference_input(query, tokenizer, config, index, "condition")[0]
                         for query in (original, normalized)]
        expected_labels = {row["id"]: row["record_id"] for row in original["candidates"]}
        actual_labels = {row["id"]: row["record_id"] for row in normalized["candidates"]}
        if first != second or expected_labels != actual_labels:
            raise ValueError("A normalized query changed its prompt or canonical answer mapping")
        audited.append({"query_id": raw["query_id"], "original_query_id": mapping["original_query_id"],
                        "variant": mapping["variant"], "prompt_sha256": stable_hash(first)})
    audit_path = CONTROL / "canonical_prompt_audit.jsonl"
    consistency.write_rows(audit_path, audited)
    paths = [test_path, *(CONTROL / name for name in files), audit_path,
             *(cohort / name for name in ("manifest.json", "base_queries.jsonl", "mapping.jsonl",
                                           "transformed_queries.jsonl"))]
    write_json(receipt, {"test_queries": len(all_queries), "consistency_queries": len(base),
                         "identical_prompts": len(audited), "implementation_sha256": sha256_file(__file__),
                         "files": {str(path): sha256_file(path) for path in paths}})


def inference_specs(subset, seed):
    data, split, _ = input_assets(subset, seed)
    run = run_root(subset, seed)
    common = {
        "seed": seed, "adapter": run / "adapter_run/adapter",
        "measurements": data, "manifest": split, "inference_batch_size": 12,
    }
    yield "raw", BASE_VIEW / "test_queries.jsonl", common
    if subset == "full":
        yield "canonical", CONTROL / "canonical_queries.jsonl", common
        yield "variants", CONTROL / "variant_queries.jsonl", common


def register(subset, seed):
    pilot_report = PILOT / "validation_predictions.jsonl.run.json"
    pilot_evaluation = PILOT / "evaluation/metrics.json"
    if json.loads(pilot_report.read_text())["status"] != "completed":
        raise ValueError("Complete the validation-only pilot before registering held-out inputs")
    training = run_root(subset, seed) / "adapter_run/run.json"
    train_report = json.loads(training.read_text())
    if train_report["status"] != "completed" or train_report["global_step"] != 625:
        raise ValueError("Register a complete 625-step formal adapter")
    prepare_controls()
    specs = []
    for name, queries, settings in inference_specs(subset, seed):
        config = llm.load_config(CONFIG, seed=seed, retrieval_mode="condition",
                                 inference_batch_size=settings["inference_batch_size"])
        settings = {k: v for k, v in settings.items() if k not in ("seed", "inference_batch_size")}
        fingerprint, digest = llm.prediction_fingerprint(SimpleNamespace(
            queries=queries, limit=None, **settings), config)
        specs.append({"name": name, "fingerprint": fingerprint, "sha256": digest})
    output = run_root(subset, seed) / "revision_freeze.json"
    manifest = {
        "status": "FROZEN", "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Post-submission revision control on the existing held-out cohort",
        "protocol_path": str(PROTOCOL), "protocol_sha256": sha256_file(PROTOCOL),
        "query_sha256": sha256_file(BASE_VIEW / "test_queries.jsonl"),
        "control_inputs_sha256": sha256_file(CONTROL / "manifest.json"),
        "consistency_manifest_sha256": sha256_file(CONTROL / "consistency/manifest.json"),
        "target_sha256": original_target_hash("test"),
        "validation_pilot_sha256": sha256_file(pilot_report),
        "validation_pilot_evaluation_sha256": sha256_file(pilot_evaluation),
        "adapter_run_sha256": sha256_file(training),
        "prediction_fingerprints": [row["sha256"] for row in specs],
        "specifications": specs,
    }
    if output.exists():
        old = json.loads(output.read_text())
        manifest["created_utc"] = old["created_utc"]
        if old != manifest:
            raise ValueError(f"Frozen inputs changed: {output}")
    else:
        write_json(output, manifest)


def predict(name, queries, settings, destination, freeze=None, limit=None):
    report = destination.with_suffix(".jsonl.run.json")
    if report.exists() and json.loads(report.read_text())["status"] == "completed":
        return
    arguments = ["predict", "--config", CONFIG, "--retrieval-mode", "condition", "--queries", queries,
                 "--output", destination]
    for key, value in settings.items():
        arguments.extend([f"--{key.replace('_', '-')}", value])
    if limit is not None:
        arguments.extend(["--limit", limit])
    if freeze is not None:
        arguments.extend(["--allow-test", "--freeze-manifest", freeze])
    if destination.exists():
        arguments.extend(["--resume", "latest"])
    invoke("solvent_select.llm", arguments, destination.parent / f"{name}.log")
    if json.loads(report.read_text())["status"] != "completed":
        raise RuntimeError(f"Inference did not complete: {report}")


def pilot():
    train(17, "full", pilot=True)
    path = BASE_VIEW / "val_queries.jsonl"
    destination = PILOT / "validation_predictions.jsonl"
    predict("validation", path,
            {"seed": 17, "adapter": PILOT / "adapter_run/adapter", "manifest": BASE_SPLIT,
             "measurements": BASE_DATA, "inference_batch_size": 12},
            destination, limit=48)
    queries = llm.sample_queries(llm.read_jsonl(path), 48, 20261025)
    selected = {query["query_id"] for query in queries}
    targets = [row for row in llm.read_jsonl(BASE_VIEW / "val_targets.jsonl") if row["query_id"] in selected]
    write_evaluation(queries, targets, llm.read_jsonl(destination), PILOT / "evaluation")


def normalize_prediction(query, prediction, mapping):
    decision = consistency.normalized(query, prediction, mapping)
    if decision is None:
        return {}
    if query["task"] == "pair":
        return {"choice": decision[0]}
    return {"ranking": list(decision)}


def aggregate_ensemble(query, votes):
    if len(votes) < 3:
        return {}
    order = {row["id"]: canonical_smiles(row["smiles"]) for row in query["candidates"]}
    if query["task"] == "pair":
        counts = Counter(vote["choice"] for vote in votes)
        return {"choice": min(counts, key=lambda label: (-counts[label], label == "TIE", order.get(label, "")))}
    rank_sums = Counter()
    for vote in votes:
        for index, label in enumerate(vote["ranking"]):
            rank_sums[label] += index
    return {"ranking": sorted(order, key=lambda label: (rank_sums[label], order[label]))}


def write_evaluation(queries, targets, predictions, output):
    metrics, details, solutes = evaluate_queries(queries, targets, predictions)
    output.mkdir(parents=True, exist_ok=True)
    details.to_parquet(output / "per_query.parquet", index=False)
    solutes.to_csv(output / "per_solute.csv", index=False)
    write_json(output / "metrics.json", metrics)
    return metrics


def control_evaluations(run, queries, targets, raw):
    canonical_queries = consistency.indexed(consistency.read(CONTROL / "canonical_queries.jsonl"))
    raw_canonical = consistency.indexed(consistency.read(run / "canonical.jsonl"))
    canonical = []
    for row in consistency.read(CONTROL / "canonical_mapping.jsonl"):
        identifier = row["query_id"]
        decision = normalize_prediction(canonical_queries[identifier], raw_canonical[identifier],
                                        row["candidate_to_original"])
        canonical.append({"query_id": row["original_query_id"], "prediction": decision})
    consistency.write_rows(run / "canonical_mapped.jsonl", canonical)
    summary = {"canonical": write_evaluation(queries, targets, canonical, run / "evaluation_canonical")}

    cohort = CONTROL / "consistency"
    base = consistency.indexed(consistency.read(cohort / "base_queries.jsonl"))
    base_targets = [target for target in targets if target["query_id"] in base]
    raw_by_id = consistency.indexed(raw)
    canonical_by_id = consistency.indexed(canonical)
    summary["consistency_accuracy"] = {
        name: write_evaluation(list(base.values()), base_targets, [results[key] for key in base],
                               run / f"evaluation_consistency_{name}")
        for name, results in (("raw", raw_by_id), ("canonical", canonical_by_id))
    }
    variants = consistency.indexed(consistency.read(run / "variants.jsonl"))
    raw_perturbations = consistency.read(cohort / "mapping.jsonl")
    consistency.write_rows(run / "raw_transformed.jsonl", [variants[row["query_id"]] for row in raw_perturbations])
    summary["raw_agreement"] = consistency.score(
        cohort, run / "raw.jsonl", run / "raw_transformed.jsonl", run / "agreement_raw",
        run / "revision_freeze.json")["by_variant_task"]
    # The tokenizer/retrieval audit established identical canonical inputs. Map the
    # same decoded decision into the rotated raw option labels for the scorer.
    canonical_rotated = []
    for row in raw_perturbations:
        prediction = canonical_by_id[row["original_query_id"]]["prediction"]
        inverse = {orig: new for new, orig in row["candidate_to_original"].items()}
        if "choice" in prediction:
            mapped = {"choice": inverse.get(prediction["choice"], prediction["choice"])}
        elif "ranking" in prediction:
            mapped = {"ranking": [inverse[label] for label in prediction["ranking"]]}
        else:
            mapped = {}
        canonical_rotated.append({"query_id": row["query_id"], "prediction": mapped})
    consistency.write_rows(run / "canonical_rotated.jsonl", canonical_rotated)
    summary["canonical_agreement"] = consistency.score(
        cohort, run / "canonical_mapped.jsonl", run / "canonical_rotated.jsonl", run / "agreement_canonical",
        run / "revision_freeze.json")["by_variant_task"]

    rows = consistency.read(CONTROL / "ensemble_mapping.jsonl")
    votes = {bank: {qid: [] for qid in base} for bank in ("first", "second")}
    for row in rows:
        original = base[row["original_query_id"]]
        labels = {candidate["id"]: candidate["id"] for candidate in original["candidates"]}
        prediction = normalize_prediction(original, variants[row["query_id"]], labels)
        if prediction:
            votes[row["bank"]][row["original_query_id"]].append(prediction)
    ensembles = {}
    for bank, by_query in votes.items():
        ensembles[bank] = [{"query_id": qid, "prediction": aggregate_ensemble(base[qid], choices),
                            "valid_votes": len(choices)} for qid, choices in by_query.items()]
        consistency.write_rows(run / f"ensemble_{bank}.jsonl", ensembles[bank])
        summary["consistency_accuracy"][f"ensemble_{bank}"] = write_evaluation(
            list(base.values()), base_targets, ensembles[bank], run / f"evaluation_ensemble_{bank}")
    agreement_rows = []
    for first, second in zip(ensembles["first"], ensembles["second"], strict=True):
        query = base[first["query_id"]]
        a = consistency.normalized(query, first)
        b = consistency.normalized(query, second)
        both = a is not None and b is not None
        agreement_rows.append({
            "solute_id": query["solute_id"], "condition_id": query["condition_id"], "task": query["task"],
            "both_valid": float(both), "exact_agreement": float(both and a == b),
            "top1_agreement": float(both and a[0] == b[0]),
        })
    df = pd.DataFrame(agreement_rows)
    counts = df.groupby(["task", "solute_id", "condition_id"]).mean().groupby(["task", "solute_id"]).mean()
    summary["ensemble_agreement"] = counts.groupby("task").mean().to_dict(orient="index")
    summary["ensemble_diagnostics"] = {
        "changed_smiles_fraction": sum(row["changed_fields"] for row in rows) / sum(row["fields"] for row in rows),
        **{bank: dict(Counter(row["valid_votes"] for row in predictions))
           for bank, predictions in ensembles.items()},
    }
    return summary


def save_summary(run, summary):
    write_json(run / "summary.json", summary)
    write_json(ROOT / "summary.json", {
        path.parent.name: json.loads(path.read_text()) for path in sorted(ROOT.glob("identity_*/summary.json"))
    })


def heldout(subset, seed, *, raw_only=False):
    run = run_root(subset, seed)
    register(subset, seed)
    freeze_path = run / "revision_freeze.json"
    specs = list(inference_specs(subset, seed))
    name, queries, settings = specs[0]
    print(f"Inference {subset=} {seed=} {name=}", flush=True)
    predict(name, queries, settings, run / f"{name}.jsonl", freeze_path)
    freeze = json.loads(freeze_path.read_text())
    restore_original_targets("test")
    query_path, target_path = (BASE_VIEW / f"test_{kind}.jsonl" for kind in ("queries", "targets"))
    if sha256_file(query_path) != freeze["query_sha256"] or sha256_file(target_path) != freeze["target_sha256"]:
        raise ValueError("Test query/target hashes differ from frozen inputs")
    queries, targets, raw = map(consistency.read, (query_path, target_path, run / "raw.jsonl"))
    if {q["query_id"] for q in queries} != {row["query_id"] for row in raw}:
        raise ValueError("Raw predictions do not cover the entire frozen test selection")
    summary = {"seed": seed, "subset": subset,
               "raw": write_evaluation(queries, targets, raw, run / "evaluation_raw")}
    if not (run / "summary.json").exists():
        save_summary(run, summary)
    if subset == "full" and not raw_only:
        for name, inputs, settings in specs[1:]:
            print(f"Inference {subset=} {seed=} {name=}", flush=True)
            predict(name, inputs, settings, run / f"{name}.jsonl", freeze_path)
        summary.update(control_evaluations(run, queries, targets, raw))
        save_summary(run, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("restore", "pilot", "prepare", "prepare-subsets", "train", "heldout", "all"))
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--subset", choices=SUBSETS, action="append")
    parser.add_argument("--raw-only", action="store_true", help="Defer the canonical and ensemble evaluations")
    args = parser.parse_args()
    if args.command == "restore":
        for partition in ("train", "val"):
            restore_original_targets(partition)
        return
    if args.command == "prepare":
        prepare_controls()
        return
    if args.command == "prepare-subsets":
        for seed in args.seed or SEEDS:
            measurement_subset_view(seed)
        return
    if args.command in ("pilot", "all"):
        pilot()
        if args.command == "pilot":
            return
    subsets = args.subset or SUBSETS
    for seed in args.seed or SEEDS:
        for subset in subsets:
            if args.command in ("train", "all"):
                print(f"Training {subset=} {seed=}", flush=True)
                train(seed, subset)
            if args.command in ("heldout", "all"):
                heldout(subset, seed, raw_only=args.raw_only or args.command == "all")
        if args.command == "all" and "full" in subsets and not args.raw_only:
            heldout("full", seed)


if __name__ == "__main__":
    main()
