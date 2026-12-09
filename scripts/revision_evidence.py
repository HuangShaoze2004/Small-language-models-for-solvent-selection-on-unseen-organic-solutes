#!/usr/bin/env python3
"""Reanalyse the archived test cohort and fit train-only solvent baselines for revision."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from importlib.metadata import version
from itertools import combinations
import json
import math
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from solvent_select.data import balanced_blocks, pair_label, stable_id
from solvent_select.error_analysis import (
    compile_patterns, load_config, matched_groups, molecule, solvent_groups,
)
from solvent_select.evaluate import evaluate_queries, parsed_prediction, read_jsonl
from solvent_select.report import bootstrap_mean, sha256_file

TIE_DEX = 0.1
BOOTSTRAP_SEED = 20261025
BOOTSTRAP_REPETITIONS = 10_000
ARCHIVED_TEST_SHA256 = "bac0c33a42836bd8347c062b062da03b59f6e130757db8f2b6580f02fb55247d"
LM_SEEDS = (17, 42, 2026)
TASK_METRICS = {"pair": ("pair_accuracy",), "rank": ("top1", "regret")}
GROUP_COLUMNS = ["solute_id", "condition_id", "task"]
ARCHIVED_PARTITIONS = {"identity": (1140, 145, 144), "scaffold": (732, 93, 144)}
CONDITIONS = ["solute_id", "source_doi", "temperature_k"]


def read_protocol(root, settings, protocol):
    manifest = pd.read_csv(root / settings["split"], dtype=str)
    if manifest.solute_id.duplicated().any():
        raise ValueError(f"Duplicate solutes in {protocol} manifest")
    counts = manifest.groupby("split").size()
    if tuple(counts.loc[["train", "val", "test"]]) != ARCHIVED_PARTITIONS[protocol]:
        raise ValueError(f"Unexpected partition size in {protocol}")
    for column in ["leakage_group"] + (["scaffold_group"] if protocol == "scaffold" else []):
        if manifest.groupby(column).split.nunique().max() != 1:
            raise ValueError(f"{column} crosses the {protocol} partitions")
    measurements = pd.read_parquet(
        root / settings["measurements"],
        columns=[*CONDITIONS, "record_id", "solvent_id", "solvent_smiles"],
    )
    measurements = measurements.merge(manifest[["solute_id", "split"]], on="solute_id",
                                      validate="many_to_one", how="left")
    if set(measurements.solute_id) != set(manifest.solute_id) or measurements.record_id.duplicated().any():
        raise ValueError(f"Measurements do not match the {protocol} manifest")
    queries = read_jsonl(root / settings["views"] / "test_queries.jsonl")
    if Counter(q["task"] for q in queries) != {"pair": 3089, "rank": 1457}:
        raise ValueError(f"Unexpected {protocol} test query composition")
    return measurements, queries


def attach_labels(data_path, records):
    solutes = sorted(records.solute_id.unique())
    labels = pd.read_parquet(data_path, columns=["record_id", "logx"],
                             filters=[("solute_id", "in", solutes)])
    if set(labels.record_id) != set(records.record_id) or not np.isfinite(labels.logx).all():
        raise ValueError(f"Labels do not match the requested partition: {data_path}")
    return records.merge(labels, on="record_id", validate="one_to_one")


def fit_solvent_prior(train):
    """Fit Bradley–Terry scores on decisive comparisons in training candidate blocks."""
    if set(train.split) != {"train"}:
        raise ValueError("Fitting the solvent prior requires training records only")
    solvents = sorted(train.solvent_smiles.unique())
    index = {solvent: i for i, solvent in enumerate(solvents)}
    wins = Counter()
    columns = ["solvent_id", "solvent_smiles", "logx"]
    for _, condition in train.groupby(CONDITIONS, sort=True)[columns]:
        records = condition.to_dict("records")
        for block in balanced_blocks(records):
            for first, second in combinations(block, 2):
                outcome = pair_label(first["logx"], second["logx"], TIE_DEX)
                if outcome != "TIE":
                    winner, loser = (first, second) if outcome == "A" else (second, first)
                    wins[index[winner["solvent_smiles"]], index[loser["solvent_smiles"]]] += 1
    if not wins:
        raise ValueError("No decisive training comparisons")
    winners, losers = np.asarray(list(wins)).T
    weight = np.asarray(list(wins.values()), dtype=float)
    ridge = 1.0

    def objective(scores):
        margins = scores[winners] - scores[losers]
        loss = np.logaddexp(0.0, -margins) @ weight + 0.5 * ridge * (scores @ scores)
        derivative = weight * expit(-margins)
        grad = (ridge * scores
                - np.bincount(winners, derivative, minlength=len(scores))
                + np.bincount(losers, derivative, minlength=len(scores)))
        return loss, grad

    optimum = minimize(objective, np.zeros(len(solvents)), method="L-BFGS-B", jac=True,
                       options={"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-7})
    if not optimum.success or not np.isfinite(optimum.x).all():
        raise RuntimeError(f"Solvent-only fit failed: {optimum.message}")
    support = np.bincount(winners, weight, minlength=len(solvents))
    support += np.bincount(losers, weight, minlength=len(solvents))
    scores = pd.DataFrame({"solvent_smiles": solvents, "score": optimum.x,
                           "training_decisive_comparisons": support.astype(int)})
    return dict(zip(solvents, optimum.x)), scores, int(weight.sum())


def archived_targets(queries, test):
    lookup = test.set_index("record_id")[CONDITIONS + ["solvent_smiles", "logx"]].to_dict("index")
    targets, sources = [], {}
    for query in queries:
        if query["split"] != "test":
            raise ValueError("Expected archived test queries")
        records = [lookup[c["record_id"]] for c in query["candidates"]]
        source = records[0]["source_doi"]
        expected_condition = stable_id("physical_condition", query["solute_id"], source,
                                       query["temperature_k"])
        if (query["condition_id"] != expected_condition
            or any(r["solute_id"] != query["solute_id"] or r["source_doi"] != source
                   or r["temperature_k"] != query["temperature_k"]
                   or r["solvent_smiles"] != c["smiles"]
                   for c, r in zip(query["candidates"], records, strict=True))):
            raise ValueError(f"Archived candidate mismatch for {query['query_id']}")
        values = {c["id"]: r["logx"] for c, r in zip(query["candidates"], records, strict=True)}
        if len(values) != len(records) or len({c["record_id"] for c in query["candidates"]}) != len(records):
            raise ValueError(f"Repeated archived candidate in {query['query_id']}")
        sources[query["query_id"]] = source
        target = {"query_id": query["query_id"], "values": values}
        if query["task"] == "pair":
            target["choice"] = pair_label(values["A"], values["B"], TIE_DEX)
        targets.append(target)
    return targets, sources


def solvent_predictions(queries, scores):
    predictions = []
    unseen_candidates = 0
    unseen_queries = 0
    unseen_solvents = set()
    for query in queries:
        candidates = query["candidates"]
        unknown = [c["smiles"] for c in candidates if c["smiles"] not in scores]
        unseen_solvents.update(unknown)
        unseen_candidates += len(unknown)
        unseen_queries += bool(unknown)
        ranked = [c["id"] for c in sorted(candidates, key=lambda c: (
            -scores.get(c["smiles"], 0.0), c["smiles"], c["id"]))]
        decision = {"choice": ranked[0]} if query["task"] == "pair" else {"ranking": ranked}
        predictions.append({"query_id": query["query_id"], **decision})
    return predictions, {
        "unseen_candidate_occurrences": unseen_candidates, "queries_with_unseen_solvent": unseen_queries,
        "unseen_solvent_smiles": sorted(unseen_solvents),
    }


def chance_and_departures(queries, targets, predictions):
    random, slices = [], []
    for query, target, prediction in zip(queries, targets, predictions, strict=True):
        qid = query["query_id"]
        if target["query_id"] != qid or prediction["query_id"] != qid:
            raise ValueError("Target and prior rows must follow the archived query order")
        values = np.asarray(list(target["values"].values()))
        best = values.max()
        row = {key: query[key] for key in ["query_id", *GROUP_COLUMNS]}
        row.update(pair_accuracy=np.nan, top1=np.nan, regret=np.nan)
        order_slice = None
        if query["task"] == "pair":
            row["pair_accuracy"] = 1 / 3  # Uniform over the three allowable labels.
            if target["choice"] == "TIE":
                group = "measured_tie"
            else:
                group = "prior_agrees" if prediction["choice"] == target["choice"] else "prior_reversed"
        else:
            ranked = prediction["ranking"]
            row["top1"] = np.mean(best - values <= TIE_DEX + 1e-12)
            row["regret"] = best - values.mean()
            group = "prior_hit" if best - target["values"][ranked[0]] <= TIE_DEX + 1e-12 else "prior_miss"
            inversion = any(pair_label(target["values"][upper], target["values"][lower], TIE_DEX) == "B"
                            for upper, lower in combinations(ranked, 2))
            order_slice = "prior_order_reversed" if inversion else "prior_order_consistent"
        random.append(row)
        slices.append({"query_id": qid, "prior_slice": group, "rank_order_slice": order_slice})
    return pd.DataFrame(random), pd.DataFrame(slices)


def macro_queries(frame, columns):
    return frame.groupby(GROUP_COLUMNS)[columns].mean().groupby(["solute_id", "task"]).mean()


def performance_rows(protocol, data_tag, method, frame):
    solutes = macro_queries(frame, ["pair_accuracy", "top1", "regret"])
    run_id = {"Solvent-only prior": f"revision_{protocol}_solvent_prior",
              "Uniform random": f"revision_{protocol}_uniform_random"}[method]
    for task, metrics in TASK_METRICS.items():
        for metric in metrics:
            values = solutes.xs(task, level="task")[metric]
            low, high = bootstrap_mean(values, BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED)
            yield dict(protocol=protocol, data_tag=data_tag, method=method, task=task, metric=metric,
                       value=values.mean(), ci_low=low, ci_high=high, solute_count=len(values),
                       runs=1, seed_sd=None, run_ids=run_id)


def direct_supervision_records(train_queries, measurements):
    if Counter(query["task"] for query in train_queries) != {"pair": 7500, "rank": 2500}:
        raise ValueError("Unexpected direct supervision question composition")
    if {query["split"] for query in train_queries} != {"train"}:
        raise ValueError("Direct supervision contains a nontraining query")
    mentioned = {candidate["record_id"] for query in train_queries for candidate in query["candidates"]}
    records = measurements.loc[measurements.record_id.isin(mentioned)]
    if set(records.split) != {"train"} or set(records.record_id) != mentioned:
        raise ValueError("Supervision candidate membership does not match training measurements")
    return records


def doi_overlap(protocol, measurements, queries, sources, training_records):
    train_dois = set(training_records.source_doi)
    training_conditions = training_records.groupby(CONDITIONS).ngroups
    for partition in ("val", "test"):
        frame = measurements.loc[measurements.split.eq(partition)]
        doi_set = set(frame.source_doi)
        shared = train_dois & doi_set
        records_shared = frame.loc[frame.source_doi.isin(shared)]
        condition_count = frame.groupby(CONDITIONS).ngroups
        shared_condition_count = records_shared.groupby(CONDITIONS).ngroups
        shared_queries = [q for q in queries if sources[q["query_id"]] in shared] if partition == "test" else []
        query_count = len(queries) if partition == "test" else None
        query_condition_count = len({q["condition_id"] for q in queries}) if partition == "test" else None
        shared_query_condition_count = len({q["condition_id"] for q in shared_queries})
        yield dict(protocol=protocol, partition=partition, training_dois=len(train_dois),
                   training_measurements=len(training_records), training_conditions=training_conditions,
                   partition_dois=len(doi_set), shared_dois=len(shared),
                   shared_doi_fraction=len(shared) / len(doi_set),
                   measurements=len(frame), shared_doi_measurements=len(records_shared),
                   shared_doi_measurement_fraction=len(records_shared) / len(frame),
                   solutes=frame.solute_id.nunique(), shared_doi_solutes=records_shared.solute_id.nunique(),
                   conditions=condition_count, shared_doi_conditions=shared_condition_count,
                   shared_doi_condition_fraction=shared_condition_count / condition_count,
                   queries=query_count, shared_doi_queries=len(shared_queries) if query_count else None,
                   shared_doi_query_fraction=len(shared_queries) / query_count if query_count else None,
                   query_conditions=query_condition_count,
                   shared_doi_query_conditions=shared_query_condition_count if query_condition_count else None,
                   shared_doi_query_condition_fraction=(shared_query_condition_count / query_condition_count
                                                        if query_condition_count else None),
                   shared_doi_list=";".join(sorted(shared)))


def original_lm_results(root, queries, targets, sources, audit):
    scores, prediction_maps, retrieval = [], [], []
    query_tasks = {q["query_id"]: q["task"] for q in queries}
    for seed in LM_SEEDS:
        run_id = f"sourceqa_identity_qwen_rag_{seed}_condition_test"
        prediction_path = root / "artifacts/runs_sourceqa" / run_id / "predictions.jsonl"
        predictions = read_jsonl(prediction_path)
        actual, per_query, _ = evaluate_queries(queries, targets, predictions, TIE_DEX)
        expected = audit[run_id]["independent_metrics"]
        for task, metrics in TASK_METRICS.items():
            for metric in metrics:
                if not math.isclose(actual["by_task"][task][metric],
                                    expected[task][metric], rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"Archive score disagreement for {run_id}, {task}/{metric}")
        scores.append(per_query)
        prediction_maps.append({pred["query_id"]: parsed_prediction(pred) for pred in predictions})
        for task in ("pair", "rank"):
            selected = [pred for pred in predictions if query_tasks[pred["query_id"]] == task]
            same_doi = [card.get("source_doi") == sources[pred["query_id"]]
                        for pred in selected for card in pred["evidence"]]
            matching = sum(any(card.get("source_doi") == sources[pred["query_id"]]
                               for card in pred["evidence"]) for pred in selected)
            retrieval.append(dict(seed=seed, task=task, queries=len(selected),
                                  queries_with_same_doi_card=matching,
                                  fraction_with_same_doi_card=matching / len(selected),
                                  retrieved_cards=len(same_doi), cards_with_same_doi=sum(same_doi)))
    combined = (pd.concat(scores).groupby(["query_id", *GROUP_COLUMNS], sort=False, as_index=False)
                [["pair_accuracy", "top1", "regret"]].mean())
    return combined, prediction_maps, pd.DataFrame(retrieval)


def departure_cohorts(prior, slices):
    labeled = prior.merge(slices, on="query_id", validate="one_to_one")
    for task, metrics in TASK_METRICS.items():
        task_frame = labeled.loc[labeled.task.eq(task)]
        for label, selected in [("all", task_frame), *task_frame.groupby("prior_slice"),
                                *task_frame.groupby("rank_order_slice")]:
            for metric in metrics:
                yield dict(task=task, slice=label, metric=metric, queries=len(selected),
                           conditions=selected.condition_id.nunique(),
                           solutes=selected.solute_id.nunique()), selected.query_id.tolist()


def prior_departures(prior, random, lm, slices):
    indexed = [frame.set_index("query_id") for frame in (prior, random, lm)]
    for cohort, ids in departure_cohorts(prior, slices):
        metric = cohort["metric"]
        prior_values, random_values, lm_values = [
            macro_queries(frame.loc[ids], [metric])[metric] for frame in indexed
        ]
        deltas = lm_values - prior_values
        low, high = bootstrap_mean(deltas, BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED)
        yield dict(**cohort, solvent_prior=prior_values.mean(), uniform_random=random_values.mean(),
                   archived_r_sft_condition=lm_values.mean(), llm_minus_prior=deltas.mean(),
                   delta_ci_low=low, delta_ci_high=high)


def property_departures(work, prior, slices):
    prior_indexed = prior.set_index("query_id").sort_index()
    metric_columns = ["pair_accuracy", "top1", "regret"]
    rows, inputs, missing = [], [], {}
    for method in ("lightgbm", "chemprop"):
        runs = {seed: work / f"identity_full_{method}_{seed}" for seed in LM_SEEDS}
        incomplete = [seed for seed, run in runs.items() if not (run / "metrics.json").is_file()]
        if incomplete:
            missing[method] = incomplete
            continue
        frames = []
        for seed, run in runs.items():
            metadata = run / "metrics.json"
            per_query = run / "per_query.parquet"
            job = json.loads(metadata.read_text())["job"]
            if (job["cohort"], job["method"], job["seed"]) != ("identity_full", method, seed):
                raise ValueError(f"Unexpected property run metadata: {metadata}")
            frame = pd.read_parquet(per_query).set_index("query_id").sort_index()
            if not frame[GROUP_COLUMNS].equals(prior_indexed[GROUP_COLUMNS]):
                raise ValueError(f"Property predictions do not match the archived test queries: {per_query}")
            for task, metrics in TASK_METRICS.items():
                if not np.isfinite(frame.loc[frame.task.eq(task), list(metrics)]).all().all():
                    raise ValueError(f"Nonfinite property scores for {task}: {per_query}")
            frames.append(frame)
            inputs.extend([metadata, per_query])
        combined = frames[0].copy()
        for metric in metric_columns:
            combined[metric] = np.mean([frame[metric].to_numpy() for frame in frames], axis=0)
        for cohort, ids in departure_cohorts(prior, slices):
            metric = cohort["metric"]
            baseline = macro_queries(prior_indexed.loc[ids], [metric])[metric]
            values = macro_queries(combined.loc[ids], [metric])[metric]
            deltas = values - baseline
            low, high = bootstrap_mean(deltas, BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED)
            rows.append(dict(**cohort, method=method, solvent_prior=baseline.mean(),
                             property_value=values.mean(), property_minus_prior=deltas.mean(),
                             delta_ci_low=low, delta_ci_high=high))
    return pd.DataFrame(rows), inputs, missing


def chemistry_tail(root, queries, targets, prediction_maps, lm, slices):
    config = load_config(root / "configs/error_analysis.yaml")
    solvents = compile_patterns(config["solvent_smarts"])
    functional_groups = compile_patterns(config["solute_functional_groups"])
    solvent_labels = cache(lambda smiles: solvent_groups(molecule(smiles), solvents))
    solute_labels = cache(lambda smiles: matched_groups(molecule(smiles), functional_groups))
    ranked = (lm.loc[lm.task.eq("rank")].merge(slices, on="query_id", validate="one_to_one")
              .sort_values(["regret", "query_id"], ascending=[False, True]).copy())
    ranked["tail"] = np.arange(len(ranked)) < math.ceil(len(ranked) / 10)
    target_lookup = {target["query_id"]: target for target in targets}
    indexed = ranked.set_index("query_id")
    classes, cases = [], []
    for q in queries:
        if q["task"] != "rank":
            continue
        qid = q["query_id"]
        values = target_lookup[qid]["values"]
        by_id = {c["id"]: c["smiles"] for c in q["candidates"]}
        best = max(values.values())
        measured = [cid for cid, value in values.items() if math.isclose(value, best, abs_tol=1e-12, rel_tol=0)]
        measured_labels = {label for cid in measured for label in solvent_labels(by_id[cid])}
        selected_labels = set()
        valid_selections = []
        for predictions in prediction_maps:
            ranking = predictions.get(qid, {}).get("ranking")
            if (isinstance(ranking, list) and len(ranking) == len(by_id)
                and all(isinstance(cid, str) for cid in ranking) and set(ranking) == set(by_id)):
                selected = by_id[ranking[0]]
                valid_selections.append(selected)
                selected_labels.update(solvent_labels(selected))
        observed = [("all", "all")]
        observed += [("measured_best_solvent", label) for label in sorted(measured_labels)]
        observed += [("model_selected_solvent_any_seed", label) for label in sorted(selected_labels)]
        observed += [("solute_functional_group", label) for label in solute_labels(q["solute_smiles"])]
        if len(valid_selections) < len(LM_SEEDS):
            observed.append(("model_selected_solvent_any_seed", "invalid_ranking"))
        classes.extend(dict(query_id=qid, role=role, chemical_class=label) for role, label in observed)
        if indexed.at[qid, "tail"]:
            cases.append(dict(query_id=qid, solute_id=q["solute_id"], solute_smiles=q["solute_smiles"],
                              condition_id=q["condition_id"], temperature_k=q["temperature_k"],
                              seed_mean_regret=indexed.at[qid, "regret"],
                              prior_miss=indexed.at[qid, "prior_slice"] == "prior_miss",
                              measured_best_smiles=";".join(sorted(by_id[cid] for cid in measured)),
                              model_selected_smiles_any_seed=";".join(sorted(set(valid_selections))),
                              valid_rankings=len(valid_selections)))
    annotated = pd.DataFrame(classes).merge(ranked, on="query_id", validate="many_to_one")
    summaries = []
    for (role, label), frame in annotated.groupby(["role", "chemical_class"]):
        tail = frame.loc[frame["tail"]]
        tail_miss = int(tail.prior_slice.eq("prior_miss").sum())
        summaries.append(dict(role=role, chemical_class=label, ranking_queries=len(frame),
                              ranking_solutes=frame.solute_id.nunique(), tail_queries=len(tail),
                              tail_solutes=tail.solute_id.nunique(), prior_miss_queries=int(frame.prior_slice.eq("prior_miss").sum()),
                              tail_prior_miss_queries=tail_miss, tail_prior_miss_fraction=tail_miss / len(tail) if len(tail) else None,
                              tail_mean_query_regret_dex=tail.regret.mean()))
    return pd.DataFrame(summaries), pd.DataFrame(cases).sort_values(
        ["seed_mean_regret", "query_id"], ascending=[False, True])


def quarantine_table(root):
    audit = root / "artifacts/audit/source_discrepancy/training_archive_check"
    removed = pd.read_csv(root / "artifacts/audit/sourceqa/quarantined_records.csv")
    matched = pd.read_csv(audit / "all_training_matches.csv")
    flagged = pd.read_csv(audit / "training_discrepancies.csv")
    if (len(removed), removed.source_doi.nunique(), len(flagged)) != (919, 18, 311):
        raise ValueError("Unexpected archived quarantine totals")
    if set(flagged.source_doi) != set(removed.source_doi):
        raise ValueError("Archived quarantine DOI lists disagree")
    if not set(flagged.record_id).issubset(set(removed.record_id) & set(matched.record_id)):
        raise ValueError("Flagged matches are inconsistent with removal evidence")
    if not (flagged.archive_minus_reference_logx.abs() > 0.3).all():
        raise ValueError("Flagged rows violate the 0.3 dex threshold")
    rows = []
    for doi, records in removed.groupby("source_doi"):
        source_flags = flagged.loc[flagged.source_doi.eq(doi)]
        offset = source_flags.archive_minus_reference_logx
        nearest_integer = round(offset.mean())
        if np.all(np.abs(offset - nearest_integer) < 0.002):
            pattern = f"Approximately {nearest_integer:+d} dex among flagged matches"
        elif offset.min() < 0 < offset.max():
            pattern = "Opposite signs across solvent series"
        elif len(offset) == 1:
            pattern = "One matched value exceeds 0.3 dex"
        else:
            pattern = "Noninteger discrepancies among flagged matches"
        rows.append(dict(source_doi=doi, removed_records=len(records),
                         matched_records=int(matched.source_doi.eq(doi).sum()),
                         flagged_records=len(source_flags), min_signed_dex=offset.min(),
                         max_signed_dex=offset.max(), pattern=pattern))
    return pd.DataFrame(rows)


def run(root, output, protocols, property_runs):
    registry_path = root / "configs/study_registry_dualqa_v2.json"
    historical_scores = root / "artifacts/audit/dualqa/independent_final_scores_v1.json"
    registry = json.loads(registry_path.read_text())
    archived = {r["run"]: r for r in json.loads(historical_scores.read_text())["runs"]}
    inputs = [registry_path, historical_scores, root / "configs/error_analysis.yaml",
              root / "artifacts/audit/sourceqa/quarantined_records.csv",
              root / "artifacts/audit/source_discrepancy/training_archive_check/all_training_matches.csv",
              root / "artifacts/audit/source_discrepancy/training_archive_check/training_discrepancies.csv"]
    performance, doi, doi_supervision, prior_scores, fit_stats = [], [], [], [], {}
    missing_property_seeds = {}
    tables = {}
    for protocol in protocols:
        settings = registry["protocols"][protocol]
        query_path = root / settings["views"] / "test_queries.jsonl"
        digest = sha256_file(query_path)
        if digest != ARCHIVED_TEST_SHA256:
            raise ValueError(f"{protocol} does not match the archived shared test view")
        train_view_path = root / settings["views"] / "train_queries.jsonl"
        inputs.extend([root / settings["measurements"], root / settings["split"], query_path, train_view_path])
        measurements, queries = read_protocol(root, settings, protocol)
        data_path = root / settings["measurements"]
        train = attach_labels(data_path, measurements.loc[measurements.split.eq("train")])
        scores, score_table, decisive_count = fit_solvent_prior(train)
        prior_scores.append(score_table.assign(protocol=protocol))
        prior_pred, unknown = solvent_predictions(queries, scores)
        test = attach_labels(data_path, measurements.loc[measurements.split.eq("test")])
        targets, sources = archived_targets(queries, test)
        random, slices = chance_and_departures(queries, targets, prior_pred)
        _, prior, _ = evaluate_queries(queries, targets, prior_pred, TIE_DEX)
        for method, frame in (("Solvent-only prior", prior), ("Uniform random", random)):
            performance.extend(performance_rows(protocol, settings["data_tag"], method, frame))
        doi.extend(doi_overlap(protocol, measurements, queries, sources, train))
        supervised = direct_supervision_records(read_jsonl(train_view_path), measurements)
        doi_supervision.extend(doi_overlap(protocol, measurements, queries, sources, supervised))
        fit_stats[protocol] = dict(training_measurements=len(train), training_solvents=len(scores),
                                   decisive_training_comparisons=decisive_count, **unknown)
        if protocol == "identity":
            inputs.extend(root / "artifacts/runs_sourceqa" / f"sourceqa_identity_qwen_rag_{seed}_condition_test"
                          / "predictions.jsonl" for seed in LM_SEEDS)
            lm, prediction_maps, tables["doi_retrieval_overlap"] = original_lm_results(
                root, queries, targets, sources, archived)
            tables["prior_departures"] = pd.DataFrame(prior_departures(prior, random, lm, slices))
            property_table, property_inputs, missing_property_seeds = property_departures(
                property_runs, prior, slices)
            if not property_table.empty:
                tables["property_departures"] = property_table
            inputs.extend(property_inputs)
            tables["chemistry_regret_tail"], tables["chemistry_regret_cases"] = chemistry_tail(
                root, queries, targets, prediction_maps, lm, slices)
    tables.update(performance=pd.DataFrame(performance), doi_overlap=pd.DataFrame(doi),
                  doi_supervision_overlap=pd.DataFrame(doi_supervision),
                  prior_scores=pd.concat(prior_scores, ignore_index=True), quarantine=quarantine_table(root))
    optional_counts = dict.fromkeys(("queries", "shared_doi_queries", "query_conditions",
                                    "shared_doi_query_conditions"), "Int64")
    for name in ("doi_overlap", "doi_supervision_overlap"):
        tables[name] = tables[name].astype(optional_counts)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False, lineterminator="\n")
    manifest = {
        "scope": "Revision analyses on archived BigSolDB 2.0 cohorts and archived identity R-SFT predictions.",
        "solvent_prior": {"method": "Bradley–Terry, every decisive comparison within training blocks",
                          "ridge": 1.0, "unseen_score": 0.0, "ties": "break by solvent SMILES, no TIE output",
                          "fit": fit_stats},
        "random": {"pair": "Uniform over A, B, TIE", "rank": "Uniform over candidate permutations",
                   "rank_hit": "Fraction of candidates within 0.1 dex of the measured best",
                   "rank_regret": "Maximum minus mean measured log mole fraction"},
        "macro_order": ["query within physical condition", "condition within solute", "solute"],
        "bootstrap": {"unit": "solute", "seed": BOOTSTRAP_SEED, "repetitions": BOOTSTRAP_REPETITIONS},
        "prior_slices": {
            "pair": "Measured ties, agreement with decisive order, and reversal of decisive order.",
            "rank": "Prior top solvent within 0.1 dex of best or not, plus any decisive inversion within the full prior order.",
        },
        "tail": "Top decile of identity ranking questions by mean regret across archived seeds, ties by query ID.",
        "archived_seeds": list(LM_SEEDS),
        "missing_property_seeds": missing_property_seeds,
        "software": {"python": platform.python_version(), **{
            package: version(package) for package in ("numpy", "pandas", "scipy", "rdkit", "pyarrow")}},
        "input_sha256": {str(path.relative_to(root) if path.is_relative_to(root) else path):
                         sha256_file(path) for path in sorted(set(inputs))},
        "script_sha256": sha256_file(__file__),
        "output_sha256": {f"{name}.csv": sha256_file(output / f"{name}.csv") for name in sorted(tables)},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--property-runs", type=Path,
                        help="Read completed fresh property evaluations from this directory")
    parser.add_argument("--identity-only", action="store_true",
                        help="Use only the files shipped in the figure-input archive")
    args = parser.parse_args()
    root = args.root.resolve()
    protocols = ("identity",) if args.identity_only else ("identity", "scaffold")
    output_name = "evidence_identity" if args.identity_only else "evidence"
    run(root, args.output or root / "results/revision" / output_name, protocols,
        args.property_runs or root / ".tmp/revision/property_runs")


if __name__ == "__main__":
    main()
