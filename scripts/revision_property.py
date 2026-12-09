#!/usr/bin/env python3
"""Prepare, run and aggregate property-model controls for the revision."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd

from solvent_select.baselines import (
    FEATURE_COLUMNS, fit_lightgbm, load_config, sha256_file, versions, write_json,
)
from solvent_select.data import assign_splits, stable_id
from solvent_select.evaluate import evaluate_queries, property_predictions, read_jsonl
from solvent_select.views import select_eval_ids

SEEDS = (17, 42, 2026)
ROLES = ("train", "val", "test")
SPLIT_SEED = 20261025
WORK = Path(".tmp/revision")
OUTPUT = Path("results/revision/property")
DATA = Path("data/processed/sourceqa/measurements.parquet")
SPLIT = Path("data/splits/sourceqa/identity.csv")
VIEWS = Path("data/views/sourceqa/identity")
LGBM = Path("configs/baselines.yaml")
CHEMPROP = Path("configs/baselines_chemprop.yaml")
IDENTITY_COHORTS = ("identity_full", "identity_matched", "identity_732",
                    "identity_random730", "identity_scaffold730", "identity_purged_doi")
RECORD_COHORTS = ("random_condition", "doi_group")
COHORTS = IDENTITY_COHORTS + RECORD_COHORTS
METRICS = {"pair_accuracy": ("pair", "pair_accuracy"), "top1": ("rank", "top1"),
           "rank_regret": ("rank", "regret")}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def sample_ids(ids, seed, count):
    if len(ids) < count:
        raise ValueError(f"Only {len(ids)} training solutes for a {count}-solute sample")
    return set(sorted(ids, key=lambda value: (stable_id("revision-solute-sample", seed, value), value))[:count])


def write_subset(frame, keep, original, folder):
    folder.mkdir(parents=True, exist_ok=True)
    subset, manifest = folder / "measurements.parquet", folder / "identity.csv"
    active = frame.loc[keep].reset_index(drop=True)
    selected_roles = original.loc[original.solute_id.isin(active.solute_id)]
    if subset.exists():
        if not pd.read_parquet(subset).equals(active):
            raise ValueError(f"Existing revision measurements differ: {subset}")
    else:
        active.to_parquet(subset, index=False)
    if manifest.exists():
        if manifest.read_text() != selected_roles.to_csv(index=False):
            raise ValueError(f"Existing revision roles differ: {manifest}")
    else:
        selected_roles.to_csv(manifest, index=False)
    return subset, manifest


def prepare_qwen_subsets():
    frame = pd.read_parquet(DATA).sort_values("record_id").reset_index(drop=True)
    original = pd.read_csv(SPLIT)
    train_ids = set(original.loc[original.split.eq("train"), "solute_id"])
    for seed in SEEDS:
        selected = sample_ids(train_ids, seed, 732)
        folder = WORK / f"identity_732_{seed}"
        write_subset(frame, ~frame.solute_id.isin(train_ids - selected), original, folder)


def record_roles(frame, cohort):
    if cohort == "random_condition":
        keys = [
            stable_id("physical_condition", solute, doi, temperature)
            for solute, doi, temperature in frame[["solute_id", "source_doi", "temperature_k"]]
            .itertuples(index=False, name=None)
        ]
    else:
        keys = frame.source_doi
    groups = frame.assign(group=keys).groupby("group").record_id.agg(list).to_dict()
    roles = assign_splits(groups, SPLIT_SEED)
    return frame.record_id.map(roles)


def custom_test_view(path, frame, roles, all_queries, all_targets):
    test_records = set(frame.loc[roles.eq("test"), "record_id"])
    queries = []
    for query in all_queries:
        candidate_roles = {candidate["record_id"] in test_records for candidate in query["candidates"]}
        if len(candidate_roles) != 1:
            raise ValueError("Test assignment broke a measured comparison")
        if True in candidate_roles:
            queries.append({**query, "split": "test"})
    selected = set(select_eval_ids(queries, pair_limit=32, seed=SPLIT_SEED))
    queries = [query for query in queries if query["query_id"] in selected]
    if {query["task"] for query in queries} != {"pair", "rank"}:
        raise ValueError("A revision split needs both measured tasks")
    queries_path, targets_path = path / "test_queries.jsonl", path / "test_targets.jsonl"
    write_jsonl(queries_path, queries)
    write_jsonl(targets_path, (all_targets[query["query_id"]] for query in queries))
    return queries_path, targets_path


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(DATA).sort_values("record_id").reset_index(drop=True)
    original = pd.read_csv(SPLIT)
    if frame.record_id.duplicated().any() or original.solute_id.duplicated().any():
        raise ValueError("Duplicate measurement or solute")
    role_by_id = original.set_index("solute_id").split
    identity_role = frame.solute_id.map(role_by_id)
    if identity_role.isna().any():
        raise ValueError("Measurement solute missing from original roles")
    train_ids = set(original.loc[original.split.eq("train"), "solute_id"])
    test_groups = set(original.loc[original.split.eq("test"), "scaffold_group"])
    novel_ids = train_ids - set(original.loc[original.scaffold_group.isin(test_groups), "solute_id"])
    if len(train_ids) != 1140 or len(novel_ids) != 730:
        raise ValueError("Unexpected identity cohort or scaffold-filtered pool population")
    questions = read_jsonl(VIEWS / "train_queries.jsonl")
    matched_ids = {candidate["record_id"] for query in questions for candidate in query["candidates"]}
    if len(questions) != 10000 or len(matched_ids) != 24632:
        raise ValueError("Unexpected matched direct supervision budget")
    if not matched_ids <= set(frame.loc[identity_role.eq("train"), "record_id"]):
        raise ValueError("A matched measurement lies outside training")
    test_dois = set(frame.loc[identity_role.eq("test"), "source_doi"])
    shared_dois = test_dois & set(frame.loc[identity_role.eq("train"), "source_doi"])
    all_queries, all_targets = [], {}
    for role in ROLES:
        all_queries.extend(read_jsonl(Path(f"data/processed/sourceqa/identity/{role}_queries.jsonl")))
        all_targets.update({row["query_id"]: row for row in read_jsonl(Path(f"data/targets/sourceqa/identity/{role}.jsonl"))})

    jobs, cohorts, overlaps = [], [], []
    for cohort in COHORTS:
        if cohort == "identity_purged_doi" and not shared_dois:
            continue
        sampled = cohort in ("identity_732", "identity_random730")
        for sample_seed in SEEDS if sampled else (0,):
            name = f"{cohort}_{sample_seed}" if sampled else cohort
            folder = WORK / name
            folder.mkdir(exist_ok=True)
            subset, split_manifest = DATA, SPLIT
            keep = pd.Series(True, index=frame.index)
            roles = record_roles(frame, cohort) if cohort in RECORD_COHORTS else identity_role
            if cohort == "identity_matched":
                keep = ~roles.eq("train") | frame.record_id.isin(matched_ids)
            elif cohort == "identity_732":
                keep = ~roles.eq("train") | frame.solute_id.isin(sample_ids(train_ids, sample_seed, 732))
            elif cohort == "identity_random730":
                keep = ~roles.eq("train") | frame.solute_id.isin(sample_ids(train_ids, sample_seed, 730))
            elif cohort == "identity_scaffold730":
                keep = ~roles.eq("train") | frame.solute_id.isin(novel_ids)
            elif cohort == "identity_purged_doi":
                keep = roles.eq("test") | ~frame.source_doi.isin(test_dois)

            active = frame.loc[keep].assign(split=roles[keep].to_numpy())
            roles_file = folder / "record_roles.csv"
            active[["record_id", "split"]].to_csv(roles_file, index=False)
            groups = {role: active.loc[active.split.eq(role)] for role in ROLES}
            if any(rows.empty for rows in groups.values()):
                raise ValueError(f"Empty role in {name}")
            if cohort == "doi_group" and active.groupby("source_doi").split.nunique().max() != 1:
                raise ValueError("DOI group crossed roles")
            if cohort == "random_condition" and active.groupby(
                    ["solute_id", "source_doi", "temperature_k"]).split.nunique().max() != 1:
                raise ValueError("Physical condition crossed roles")
            if cohort in RECORD_COHORTS:
                queries_path, targets_path = custom_test_view(folder, frame, roles, all_queries, all_targets)
            else:
                queries_path, targets_path = VIEWS / "test_queries.jsonl", VIEWS / "test_targets.jsonl"
                if not keep.all():
                    subset, split_manifest = write_subset(frame, keep, original, folder)
                if not groups["test"].record_id.equals(frame.loc[identity_role.eq("test"), "record_id"]):
                    raise ValueError("An identity control changed the protected test cohort")

            queries = read_jsonl(queries_path)
            for role, rows in groups.items():
                cohorts.append({"cohort": cohort, "sample_seed": sample_seed, "role": role,
                                "records": len(rows), "solutes": rows.solute_id.nunique(),
                                "dois": rows.source_doi.nunique(), "scaffolds": rows.scaffold_group.nunique(),
                                "test_pairs": sum(query["task"] == "pair" for query in queries) if role == "test" else None,
                                "test_rankings": sum(query["task"] == "rank" for query in queries) if role == "test" else None})
            for column in ("source_doi", "solute_id", "leakage_group", "scaffold_group"):
                for left, right in (("train", "test"), ("val", "test"), ("train", "val")):
                    shared = set(groups[left][column]) & set(groups[right][column])
                    overlaps.append({"cohort": cohort, "sample_seed": sample_seed,
                                     "left_role": left, "right_role": right, "identifier": column,
                                     "shared_ids": len(shared),
                                     "right_records_shared": int(groups[right][column].isin(shared).sum()),
                                     "right_records_total": len(groups[right])})
            paths = dict(data=subset, split=split_manifest, roles=roles_file,
                         queries=queries_path, targets=targets_path)
            hashes = {key: sha256_file(path) for key, path in paths.items()}
            methods = ["lightgbm"]
            if cohort in ("identity_full", "identity_matched", "identity_732"):
                methods.append("chemprop")
            for seed in (sample_seed,) if sampled else SEEDS:
                for method in methods:
                    jobs.append({"cohort": cohort, "seed": seed, "method": method,
                                 "paths": {key: str(path) for key, path in paths.items()}, "sha256": hashes})

    freeze = {"status": "FROZEN", "analysis": "reviewer-requested supplemental controls",
              "created_utc": utc(), "split_seed": SPLIT_SEED, "jobs": jobs,
              "split_sha256": sorted({job["sha256"]["split"] for job in jobs}),
              "config_sha256": {str(path): sha256_file(path) for path in (
                  LGBM, CHEMPROP, Path("scripts/revision_property.py"),
                  Path("src/solvent_select/baselines.py"), Path("src/solvent_select/chemprop_runner.py"),
              )}}
    pd.DataFrame(cohorts).to_csv(OUTPUT / "cohorts.csv", index=False)
    pd.DataFrame(overlaps).to_csv(OUTPUT / "split_overlap.csv", index=False)
    write_json(OUTPUT / "freeze.json", freeze)


def check_job(job):
    for name, path in job["paths"].items():
        if sha256_file(path) != job["sha256"][name]:
            raise ValueError(f"Frozen input changed: {path}")


def fit_lgbm_job(job, destination, threads):
    config = replace(load_config(str(LGBM)), num_threads=threads)
    roles = pd.read_csv(job["paths"]["roles"], dtype=str).set_index("record_id").split
    def load(role, labels=False):
        identifiers = sorted(roles.index[roles.eq(role)])
        data = pd.read_parquet(job["paths"]["data"], columns=FEATURE_COLUMNS + (["logx"] if labels else []),
                               filters=[("record_id", "in", identifiers)])
        if len(data) != len(identifiers) or set(data.record_id) != set(identifiers):
            raise ValueError(f"Frozen {role} records do not match measurement input")
        return data.sort_values("record_id")
    history_path = destination / "training.json"
    started = time.monotonic()
    train, val = load("train", labels=True), load("val", labels=True)
    model, features, history, x_val = fit_lightgbm(train, val, config, job["seed"])
    model.booster_.save_model(str(destination / "model.txt"))
    joblib.dump(features, destination / "features.joblib", compress=3)
    test = load("test")
    estimates = test[["record_id"]].assign(pred_logx=model.predict(features.transform(test)))
    write_json(history_path, {"status": "completed", "seed": job["seed"], "config": asdict(config),
                              "versions": versions(), "best_iteration": int(model.best_iteration_),
                              "train_records": len(train), "val_records": len(val),
                              "validation_rmse": float(np.sqrt(np.mean((model.predict(x_val) - val.logx.to_numpy()) ** 2))),
                              "elapsed_seconds": time.monotonic() - started, "history": history})
    return estimates


def fit_chemprop_job(job, destination, python, accelerator):
    run = destination / "chemprop"
    prefix = [python, "-m", "solvent_select.chemprop_runner"]
    environment = dict(os.environ, PYTHONPATH=str(Path("src").resolve()),
                       OMP_NUM_THREADS="6", MKL_NUM_THREADS="6")
    metadata = run / "metadata.json"
    if not metadata.exists() or json.loads(metadata.read_text())["status"] != "completed":
        if metadata.exists() and not (run / "checkpoints/last.ckpt").is_file():
            run.rename(run.with_name(f"chemprop_failed_{time.time_ns()}"))
        args = [*prefix, "train", "--data", job["paths"]["data"], "--splits", job["paths"]["split"],
                "--seed", str(job["seed"]), "--config", str(CHEMPROP), "--output", str(run),
                "--accelerator", accelerator]
        if metadata.exists():
            args.append("--resume")
        subprocess.run(args, env=environment, check=True)
    result = run / "predictions_test.parquet"
    if not result.is_file():
        subprocess.run([*prefix, "predict", "--run", str(run), "--partition", "test",
                        "--accelerator", accelerator, "--freeze-manifest", str(OUTPUT / "freeze.json")],
                       env=environment, check=True)
    return pd.read_parquet(result)


def run_one(job, args):
    check_job(job)
    destination = WORK / "property_runs" / f'{job["cohort"]}_{job["method"]}_{job["seed"]}'
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "metrics.json").exists():
        prior = json.loads((destination / "metrics.json").read_text())
        if prior["job"] != job:
            raise ValueError(f"Run used different frozen inputs: {destination}")
        return
    print(f"Running {destination}", flush=True)
    prediction_file = destination / "predictions.parquet"
    if prediction_file.exists():
        estimates = pd.read_parquet(prediction_file)
    else:
        estimates = (fit_lgbm_job(job, destination, args.threads) if job["method"] == "lightgbm"
                     else fit_chemprop_job(job, destination, args.chemprop_python, args.chemprop_accelerator))
        temporary = destination / "predictions.part.parquet"
        estimates.to_parquet(temporary, index=False)
        temporary.replace(prediction_file)
    queries = read_jsonl(job["paths"]["queries"])
    predictions = property_predictions(queries, estimates)
    targets = read_jsonl(job["paths"]["targets"])
    metrics, details, per_solute = evaluate_queries(queries, targets, predictions)
    if metrics["missing_predictions"] or (details.covered != 1.0).any():
        raise ValueError(f"Missing or invalid prediction in {destination}")
    details.to_parquet(destination / "per_query.parquet", index=False)
    per_solute.to_csv(destination / "per_solute.csv", index=False)
    write_json(destination / "metrics.json", {"job": job, "evaluated_utc": utc(),
                                               "predictions_sha256": sha256_file(prediction_file),
                                               "metrics": metrics})


def aggregate(jobs):
    with (WORK / "property_aggregation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_aggregate(jobs)


def write_aggregate(jobs):
    rows = []
    for job in jobs:
        prefix = f'{job["cohort"]}_{job["method"]}_{job["seed"]}'
        path = WORK / "property_runs" / prefix / "metrics.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        if payload["job"] != job:
            raise ValueError(f"Prior evaluation inputs differ: {path}")
        for metric, (task, key) in METRICS.items():
            scores = payload["metrics"]["by_task"][task]
            rows.append(dict(cohort=job["cohort"], method=job["method"], seed=job["seed"],
                             metric=metric, value=scores[key], queries=scores["queries"],
                             solutes=scores["solutes"], metrics_sha256=sha256_file(path)))
    if not rows:
        return
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    summaries = []
    references = {"identity_matched": "identity_full", "identity_732": "identity_full",
                  "identity_scaffold730": "identity_random730", "identity_purged_doi": "identity_full"}
    for (cohort, method, metric), part in metrics.groupby(["cohort", "method", "metric"]):
        scores = part.set_index("seed").value
        reference = references.get(cohort)
        base = metrics.loc[metrics.cohort.eq(reference) & metrics.method.eq(method) & metrics.metric.eq(metric)]
        delta = scores - base.set_index("seed").value
        summaries.append(dict(cohort=cohort, method=method, metric=metric, mean=scores.mean(),
                              seed_min=scores.min(), seed_max=scores.max(), seed_sd=scores.std(),
                              n_seeds=len(scores), reference=reference,
                              delta_vs_paired_reference=delta.mean() if delta.notna().any() else None))
    pd.DataFrame(summaries).to_csv(OUTPUT / "summary.csv", index=False)
    write_json(OUTPUT / "status.json", {"complete_jobs": len(rows) // len(METRICS),
                                        "expected_jobs": len(jobs), "utc": utc()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "prepare-qwen-subsets", "run", "aggregate"))
    parser.add_argument("--method", choices=("lightgbm", "chemprop"))
    parser.add_argument("--cohort", choices=COHORTS)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--threads", type=int, choices=range(1, 13), default=4)
    parser.add_argument("--chemprop-python", default=".venv-revision-chemprop/bin/python")
    parser.add_argument("--chemprop-accelerator", default="cpu", choices=("cpu", "gpu"))
    args = parser.parse_args()
    path = OUTPUT / "freeze.json"
    if args.action == "prepare-qwen-subsets":
        prepare_qwen_subsets()
        return
    if args.action == "prepare":
        if path.is_file():
            raise FileExistsError("Revision controls are already frozen")
        prepare()
        return
    freeze = json.loads(path.read_text())
    if freeze["status"] != "FROZEN":
        raise ValueError("Revision specification is not frozen")
    for key, expected in freeze["config_sha256"].items():
        if sha256_file(key) != expected:
            raise ValueError(f"Frozen configuration changed: {key}")
    if args.action == "run":
        selected = [job for job in freeze["jobs"] if all(
            getattr(args, key) in (None, job[key]) for key in ("method", "cohort", "seed"))]
        for job in selected:
            run_one(job, args)
    else:
        aggregate(freeze["jobs"])


if __name__ == "__main__":
    sys.exit(main())
