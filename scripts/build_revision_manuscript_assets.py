#!/usr/bin/env python3
"""Render revision tables, prose snippets, and figures from completed run summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, Patch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
QWEN_RUNS = Path("artifacts/runs_revision_qwen")
QWEN_RESULTS = RESULTS / "revision/qwen"
PROTOCOLS = ("identity", "scaffold")
METRICS = ("pair_accuracy", "top1", "regret")
CORE = (
    "Uniform random", "Solvent-only prior", "Nearest neighbor",
    "LightGBM", "Chemprop", "Base LM / no retrieval", "Ordinary SFT / no retrieval",
    "Retrieval SFT / structure", "Retrieval SFT / condition",
)
DISPLAY = {
    "Base LM / no retrieval": "Base model",
    "Ordinary SFT / no retrieval": "Ordinary SFT",
    "Retrieval SFT / structure": "R-SFT / structure",
    "Retrieval SFT / condition": "R-SFT / condition",
    "SFT / none": "Ordinary SFT",
    "R-SFT / structure": "R-SFT / structure",
    "R-SFT / condition": "R-SFT / condition",
}
INK, TEAL, PURPLE, GREY, ORANGE, BLUE = "#233147", "#087c7f", "#694ba2", "#687589", "#c27327", "#3476a2"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_audit_count():
    relative = QWEN_RUNS / "control_inputs"
    directory = ROOT / relative
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        directory = QWEN_RESULTS
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            return 0
    manifest = read_json(manifest_path)
    audit = relative / "canonical_prompt_audit.jsonl"
    raw = (directory / audit.name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["files"][str(audit)]:
        raise ValueError("Canonical prompt-audit checksum differs from its manifest")
    count = sum(bool(line.strip()) for line in raw.splitlines())
    if count != manifest["identical_prompts"] or count != 2 * manifest["consistency_queries"]:
        raise ValueError("Canonical prompt-audit count disagrees with its cohort")
    return count


def select(rows, **keys):
    matching = [row for row in rows if all(row[k] == v for k, v in keys.items())]
    if len(matching) != 1:
        raise ValueError(f"Expected one result for {keys}, got {len(matching)}")
    return matching[0]


def esc(value):
    substitutions = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$"}
    return "".join(substitutions.get(c, c) for c in str(value))


def put(folder, filename, text):
    (folder / filename).write_text(text.strip() + "\n", encoding="utf-8")


def tabular(headers, rows, align):
    lines = [
        r"\begingroup\footnotesize\setlength{\tabcolsep}{3pt}",
        rf"\begin{{tabular}}{{{align}}}", r"\toprule",
        " & ".join(headers) + r" \\", r"\midrule",
        *(" & ".join(map(str, row)) + r" \\" for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\endgroup",
    ]
    return "\n".join(lines)


def table(headers, rows, align, label, caption):
    return (
        r"\begin{table}[t]" + "\n" + rf"\caption{{{caption}}}" + "\n"
        + rf"\label{{{label}}}" + "\n" + r"\centering" + "\n"
        + tabular(headers, rows, align) + "\n" + r"\end{table}"
    )


def longtable(headers, rows, align, label, caption):
    heading = " & ".join(headers) + r" \\"
    return "\n".join([
        r"\begingroup\footnotesize\setlength{\tabcolsep}{2pt}",
        rf"\begin{{longtable}}{{{align}}}", rf"\caption{{{caption}}}\label{{{label}}}\\",
        r"\toprule", heading, r"\midrule\endfirsthead",
        r"\toprule", heading, r"\midrule\endhead",
        *(" & ".join(map(str, row)) + r" \\" for row in rows),
        r"\bottomrule", r"\end{longtable}", r"\endgroup",
    ])


def fmt(value, metric, signed=False):
    factor = 1 if metric in {"regret", "rank_regret"} else 100
    decimals = 3 if factor == 1 else 2
    return format(float(value) * factor, ("+" if signed else "") + f".{decimals}f")


def pct(value, decimals=1):
    return f"{float(value) * 100:.{decimals}f}" + r"\%"


def triple(pair, hit, regret):
    return [fmt(pair, "pair_accuracy"), fmt(hit, "top1"), fmt(regret, "regret")]


def resources(source):
    rows = read_csv(source / "figures/fig9_resources_inference.csv")
    result = [
        ["Training", "Ordinary SFT", "23.50--23.84 min", "7.98--8.05"],
        ["Training", "Mixed-retrieval SFT", "81.99--83.16 min", "7.67--7.74"],
    ]
    for method in ("SFT / none", "R-SFT / structure", "R-SFT / condition"):
        subset = [row for row in rows if row["protocol"] == "identity" and row["method"] == method]
        if len(subset) != 3:
            raise ValueError("Original resource summary must retain the three runs")
        times = [float(row["wall_minutes"]) * 60 / 4546 for row in subset]
        memory = [float(row["peak_allocated_gib"]) for row in subset]
        allocated = f"{min(memory):.2f}" if min(memory) == max(memory) else f"{min(memory):.2f}--{max(memory):.2f}"
        result.append(["Identity inference", DISPLAY[method], f"{min(times):.3f}--{max(times):.3f} s/question", allocated])
    return table(
        ["Stage", "Training or retrieval", "Wall time", "Peak allocation (GiB)"],
        result, "llrr", "tab:revision-resources",
        "Observed resource use on the original single RTX 4090. Inference includes 4,546 questions per run.",
    )


def contrasts():
    names = {"pair_accuracy": "Pair accuracy (pp)", "top1": "Best-solvent hit (pp)", "regret": "Regret (dex)"}
    rows = []
    for protocol in PROTOCOLS:
        for result in read_json(RESULTS / f"{protocol}_primary_condition_minus_structure.json")["comparisons"]:
            metric = result["metric"]
            scale = 1 if metric == "regret" else 100
            signed = lambda value: f"{value * scale:+.3f}"
            interval = "[" + ", ".join(map(signed, result["ci95"])) + "]"
            seed_values = " / ".join(map(signed, result["individual_seed_differences"]))
            rows.append([protocol.capitalize(), names[metric], signed(result["difference_first_minus_second"]), interval, seed_values])
    return tabular(["Protocol", "Metric", "Difference", "95\\% interval", "Per-seed differences"], rows, "llrrr")


def metric_rows(path):
    historical = read_csv(RESULTS / "performance.csv")
    revised = read_csv(path)
    result = {}
    for protocol in PROTOCOLS:
        for method in CORE:
            for metric in METRICS:
                result[protocol, method, metric] = select(
                    revised if method in CORE[:2] else historical,
                    protocol=protocol, method=method, metric=metric,
                )
    return result


def performance_table(data):
    groups = []
    for protocol in PROTOCOLS:
        for index, method in enumerate(CORE):
            measures = []
            for metric in METRICS:
                row = data[protocol, method, metric]
                value, low, high = (fmt(row[c], metric) for c in ("value", "ci_low", "ci_high"))
                measures.append(fr"{value} [{low}, {high}]")
            groups.append([protocol.capitalize() if index == 0 else "", DISPLAY.get(method, method), *measures])
    return tabular(
        ["Protocol", "Method", "Pair accuracy (\\%)", "Best hit (\\%)", "Regret (dex)"],
        groups, "llrrr",
    )


def plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": GREY, "axes.linewidth": .55,
        "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
    })


def save_figure(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png", dpi=600)
    plt.close(fig)


def performance_plot(data, folder):
    fig, axes = plt.subplots(2, 3, figsize=(174 / 25.4, 130 / 25.4), sharey=True)
    labels = ("Pair accuracy (%)", "Best-solvent hit (%)", "Ranking regret (dex)")
    colors = (GREY, ORANGE, GREY, PURPLE, PURPLE, GREY, BLUE, BLUE, TEAL)
    for i, protocol in enumerate(PROTOCOLS):
        for j, (metric, label) in enumerate(zip(METRICS, labels, strict=True)):
            ax = axes[i, j]
            scale = 1 if metric == "regret" else 100
            ax.axhspan(.58, 1.42, facecolor=ORANGE, alpha=.09, zorder=0)
            ax.axhspan(7.58, 8.42, facecolor=TEAL, alpha=.08, zorder=0)
            for k, method in enumerate(CORE):
                row = data[protocol, method, metric]
                value, low, high = [float(row[name]) * scale for name in ("value", "ci_low", "ci_high")]
                ax.errorbar(
                    value, k, xerr=[[max(0, value - low)], [max(0, high - value)]],
                    fmt="D" if k < 2 else "o", markersize=3.7, lw=1, capsize=2,
                    color=colors[k], zorder=2, markeredgewidth=.35, markeredgecolor="white",
                )
            ax.set(ylim=(len(CORE) - .45, -.55), xlabel=label)
            ax.set_xlim((0, 1.08) if scale == 1 else (15, 90))
            ax.set_yticks(range(len(CORE)), [DISPLAY.get(method, method) for method in CORE])
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", alpha=.18, lw=.55)
            ax.spines[["top", "right"]].set_visible(False)
            title = f"({chr(97 + i * 3 + j)})" + (f" {protocol.capitalize()}" if j == 0 else "")
            ax.set_title(title, loc="left", fontsize=8.5, weight="bold", pad=5)
    fig.subplots_adjust(left=.255, right=.993, top=.943, bottom=.095, wspace=.27, hspace=.37)
    save_figure(fig, folder, "fig2_performance")



def contrasts_plot(folder):
    data = [read_json(RESULTS / f"{protocol}_primary_condition_minus_structure.json") for protocol in PROTOCOLS]
    labels = ("Pair accuracy (pp)", "Best-solvent hit (pp)", "Ranking regret (dex)")
    fig, axes = plt.subplots(1, 3, figsize=(174 / 25.4, 58 / 25.4), sharey=True)
    for j, (ax, metric, label, threshold) in enumerate(zip(axes, METRICS, labels, (2, None, -.05), strict=True)):
        for i, (result, color) in enumerate(zip(data, (TEAL, ORANGE), strict=True)):
            row = next(r for r in result["comparisons"] if r["metric"] == metric)
            scale = 1 if metric == "regret" else 100
            value = scale * row["difference_first_minus_second"]
            lo, hi = (scale * x for x in row["ci95"])
            ax.errorbar(value, i, xerr=[[value - lo], [hi - value]], fmt="o" if i == 0 else "D",
                        color=color, markersize=4.6, capsize=2.7, lw=1.15)
        ax.axvline(0, color=GREY, lw=.8)
        if threshold is not None:
            ax.axvline(threshold, color=PURPLE, lw=.9, linestyle="--")
        ax.set_yticks([0, 1], [protocol.capitalize() for protocol in PROTOCOLS])
        ax.set(ylim=(1.55, -.55), xlabel=label)
        ax.set_title(f"({chr(97 + j)}) Condition minus structure", loc="left", fontsize=7.8, weight="bold")
        ax.grid(axis="x", alpha=.18, lw=.55)
        ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=.128, right=.988, bottom=.27, top=.81, wspace=.28)
    fig.text(.547, .046, "Dashed lines indicate internally prespecified practical-effect thresholds",
             ha="center", fontsize=7.3, color=GREY)
    save_figure(fig, folder, "fig3_contrasts")

def workflow(folder):
    fig, ax = plt.subplots(figsize=(174 / 25.4, 65 / 25.4))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, w, h, color, title):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.009,rounding_size=.017",
                               facecolor=color + "0c", edgecolor=color, lw=.8)
        ax.add_patch(patch)
        ax.text(x + .017, y + h - .064, title, color=color, fontweight="bold", fontsize=8.5)

    def arrow(p, q, color=GREY):
        ax.annotate("", xy=q, xytext=p, arrowprops={"arrowstyle": "-|>", "color": color, "lw": .9})

    box(.025, .18, .29, .73, BLUE, "Query")
    angles = [math.pi / 3 * i for i in range(6)]
    vertices = [(0.115 + .04 * math.cos(a), .58 + .087 * math.sin(a)) for a in angles]
    for i in range(6):
        a, b = vertices[i], vertices[(i + 1) % 6]
        ax.plot((a[0], b[0]), (a[1], b[1]), color=INK, lw=1)
    # The aspect transform used for the chemical ring also applies to its inner bonds.
    ax.add_patch(Ellipse((.115, .58), .05, .109, fill=False, color=INK, lw=.65))
    ax.plot([.155, .185], [.58, .58], color=INK, lw=1)
    ax.text(.189, .58, "OH", va="center", fontsize=8)
    ax.text(.042, .40, "Solute at 298 K", fontsize=8)
    ax.text(.042, .30, "A  Ethanol   B  Acetone", fontsize=7.3)
    ax.text(.042, .225, "C  Water", fontsize=7.3)

    box(.386, .18, .29, .73, TEAL, "Training evidence card")
    ax.text(.403, .72, "Related solute at 303 K", fontsize=7.8)
    ax.text(.404, .595, "Solvent", fontweight="bold", fontsize=7.0)
    ax.text(.657, .595, "Measured log$_{10}$ x", ha="right", fontweight="bold", fontsize=7.0)
    for y, solvent, value in ((.488, "Ethanol", "−1.8"), (.386, "Acetone", "−1.4"), (.284, "Water", "−3.1")):
        ax.plot([.403, .657], [y + .056, y + .056], color=TEAL, alpha=.24, lw=.55)
        ax.text(.404, y, solvent, fontsize=7.3)
        ax.text(.657, y, value, ha="right", fontsize=7.3)
    arrow((.319, .55), (.375, .55), TEAL)

    box(.748, .18, .23, .73, PURPLE, "Decision")
    ax.text(.766, .721, "4B language model", fontsize=7.8)
    ax.text(.766, .583, "Pair   B", fontsize=8.0, weight="bold")
    ax.text(.766, .455, "Rank  B  >  A  >  C", fontsize=8.0, weight="bold")
    ax.text(.766, .275, "Score on held-out\nmeasurements", fontsize=7.2, linespacing=1.3)
    arrow((.682, .55), (.737, .55), PURPLE)
    ax.text(.5, .055, "Match cards by solute similarity, solvent identity and temperature", ha="center", fontsize=7.5)
    fig.subplots_adjust(left=.005, right=.995, top=.985, bottom=.005)
    save_figure(fig, folder, "fig1_workflow")


def chemistry_plot(rows, folder):
    panels = (
        ("measured_best_solvent", "Measured best solvent"),
        ("model_selected_solvent_any_seed", "Model-selected solvent"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(174 / 25.4, 75 / 25.4))
    for i, (ax, (role, title)) in enumerate(zip(axes, panels, strict=True)):
        subset = [r for r in rows if r["role"] == role and int(r["tail_queries"]) > 0]
        subset.sort(key=lambda r: (-int(r["tail_queries"]), r["chemical_class"]))
        subset = subset[:6]
        y = list(range(len(subset)))
        total = [int(r["tail_queries"]) for r in subset]
        missed = [int(r["tail_prior_miss_queries"]) for r in subset]
        ax.barh(y, total, height=.62, color=TEAL, alpha=.73, label="Prior hit")
        ax.barh(y, missed, height=.62, color=ORANGE, label="Prior miss")
        names = [r["chemical_class"].replace("_", " ").capitalize() for r in subset]
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlabel("High-regret ranking questions")
        ax.set_title(f"({chr(97 + i)}) {title}", loc="left", fontsize=8.5, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.16, lw=.6)
        ax.set_axisbelow(True)
    handles = [
        Patch(facecolor=ORANGE, label="Solvent prior miss"),
        Patch(facecolor=TEAL, alpha=.73, label="Solvent prior hit"),
    ]
    fig.legend(handles=handles, loc="lower center", frameon=False, ncols=2)
    fig.subplots_adjust(left=.227, right=.985, bottom=.24, top=.88, wspace=.93)
    save_figure(fig, folder, "fig5_cases")


QUARANTINE_LABEL = "tab:si-revision-quarantine"
SOURCE_LABEL = "tab:si-revision-source"
PRETTY_SLICES = {
    "all": "All", "measured_tie": "Measured tie", "prior_agrees": "Prior agrees",
    "prior_reversed": "Prior reversed", "prior_hit": "Prior hits",
    "prior_miss": "Prior misses", "prior_order_reversed": "Order reversed",
    "prior_order_consistent": "Order consistent",
}
METRIC_NAMES = {"pair_accuracy": "Pair accuracy", "top1": "Best-solvent hit", "regret": "Regret"}


def evidence_outputs(source, generated):
    evidence = RESULTS / "revision/evidence"
    performance = metric_rows(evidence / "performance.csv")
    put(generated, "main_performance.tex", performance_table(performance))
    performance_plot(performance, source / "figures")

    coverage = read_json(evidence / "manifest.json")["solvent_prior"]["fit"]
    identity_coverage = coverage["identity"]
    scaffold_coverage = coverage["scaffold"]
    put(generated, "revision-solvent-support.tex", f"""
The original partitions control solute membership. Some test questions
incidentally included solvents absent from the training bank:
{len(identity_coverage["unseen_solvent_smiles"])} solvent identities in
{identity_coverage["queries_with_unseen_solvent"]} identity-protocol questions
and {len(scaffold_coverage["unseen_solvent_smiles"])} in
{scaffold_coverage["queries_with_unseen_solvent"]} scaffold-protocol questions.
""")

    doi, quarantine, departures, chemistry = (
        read_csv(evidence / f"{name}.csv")
        for name in ("doi_overlap", "quarantine", "prior_departures", "chemistry_regret_tail")
    )

    direct_doi = read_csv(evidence / "doi_supervision_overlap.csv")
    actual_retrieval = read_csv(evidence / "doi_retrieval_overlap.csv")
    retrieval_hits = [
        sum(int(r["queries_with_same_doi_card"]) for r in actual_retrieval if int(r["seed"]) == seed)
        for seed in QWEN_SEEDS
    ]
    identity_direct = select(direct_doi, protocol="identity", partition="test")
    identity = select(doi, protocol="identity", partition="test")
    scaffold = select(doi, protocol="scaffold", partition="test")
    put(generated, "revision-source-summary.tex", fr"""
In the identity protocol, {identity["shared_dois"]} of {identity["partition_dois"]}
test DOIs also appear in training, covering {identity["shared_doi_measurements"]} of
{identity["measurements"]} test measurements ({pct(identity["shared_doi_measurement_fraction"])}) and
{identity["shared_doi_queries"]} of the 4,546 test questions. The scaffold
training bank shares {scaffold["shared_dois"]} test DOIs, covering
{scaffold["shared_doi_measurements"]} test measurements.
The identity SFT question view draws on {identity_direct["shared_dois"]} shared
DOIs. Across the three archived seeds, {span(retrieval_hits)} questions
per seed used at least one condition-retrieval card from the test
query's publication. DOI is retained for the provenance audit and absent
from the serialized prompts. Solute separation therefore permits
shared source-specific measurement patterns. Section S12 of the Supplementary Information gives
the role-wise overlap. The LightGBM source-separated experiments probe
this dependence (Table~\ref{{tab:revision-training}}).
""")
    rows = []
    for row in quarantine:
        number = lambda key: float(row[key])
        rows.append([
            r'\nolinkurl{' + row["source_doi"] + "}", row["removed_records"], row["matched_records"],
            row["flagged_records"], f'[{number("min_signed_dex"):+.3f}, {number("max_signed_dex"):+.3f}]',
            esc(row["pattern"].replace(" among flagged matches", "")),
        ])
    put(generated, "revision-quarantine.tex", longtable(
        ["DOI", "Removed", "Matched", "Flagged", "Signed dex range", "Pattern among flags"],
        rows, r"@{}lrrrlp{0.22\textwidth}@{}", QUARANTINE_LABEL,
        "Source-level quarantine in the identity protocol. Signed discrepancies are BigSolDB minus ThermoML "
        "$\\log_{10}$ mole fraction among exact matches exceeding 0.3 dex in magnitude. Removal covers all "
        "919 records from the 18 DOIs. There were 915 matches and 311 flagged matches. "
        "Integer-dex offsets are compatible with a change of scale, while other patterns have unresolved origins.",
    ))
    ratio = lambda row: f'{row["shared_doi_measurements"]}/{row["measurements"]}'
    overlap_rows = []
    for name, comparison in (("Full bank", doi), ("SFT records", direct_doi)):
        for row in comparison:
            q = row["shared_doi_queries"]
            overlap_rows.append([
                row["protocol"].capitalize(), name, {"val": "Val.", "test": "Test"}[row["partition"]],
                row["training_dois"], row["partition_dois"], row["shared_dois"], ratio(row),
                f'{q}/{row["queries"]}' if q else "---",
            ])
    source_table = longtable(
        ["Protocol", "Training set", "Role", "Train DOIs", "Role DOIs", "Shared", "Shared records", "Shared $q$"],
        overlap_rows, "@{}lllrrrrr@{}", SOURCE_LABEL,
        "DOI overlap with full training banks and the records underlying each SFT view. Fractions use all records or "
        "decision questions in the stated held-out role. The accompanying CSV identifies the shared DOIs and reports "
        "unique-solute and physical-condition counts.",
    )

    prior = [float(performance["identity", "Solvent-only prior", metric]["value"]) for metric in METRICS]
    random_scores = [float(performance["identity", "Uniform random", metric]["value"]) for metric in METRICS]
    all_rank_hit = select(departures, slice="all", task="rank", metric="top1")
    reversed_order = select(departures, slice="prior_order_reversed", task="rank", metric="top1")
    missed = select(departures, slice="prior_miss", task="rank", metric="top1")
    prior_already_hit = select(departures, slice="prior_hit", task="rank", metric="top1")
    reversed_pair = select(departures, slice="prior_reversed", task="pair", metric="pair_accuracy")
    put(generated, "revision-baseline-summary.tex", fr"""
The identity solvent prior reached {pct(prior[0])} pair accuracy, {pct(prior[1])}
best-solvent hit and {prior[2]:.3f}-dex regret. Uniform random choice reached
{pct(random_scores[0])}, {pct(random_scores[1])} and {random_scores[2]:.3f} dex,
respectively. The base model's 27.52\% best-solvent hit was below uniform
random choice. The original condition-retrieval SFT improved best-solvent
hit over the prior by {fmt(all_rank_hit["llm_minus_prior"], "top1", signed=True)}
percentage points (95\% paired solute-bootstrap interval
[{fmt(all_rank_hit["delta_ci_low"], "top1", signed=True)},
{fmt(all_rank_hit["delta_ci_high"], "top1", signed=True)}]).
Where the prior selected a solvent outside the measured best set
({missed["queries"]} questions, {missed["solutes"]} solutes), the model
recovered a measured best choice in {pct(missed["archived_r_sft_condition"])}
under solute-level aggregation. Where the prior already hit
({prior_already_hit["queries"]} questions), the model's hit rate was
{pct(prior_already_hit["archived_r_sft_condition"])}. The model's hit rate was
{pct(reversed_order["archived_r_sft_condition"])} versus
{pct(reversed_order["solvent_prior"])} on {reversed_order["queries"]}
rankings with at least one decisive measured order reversal.
The model correctly labeled {pct(reversed_pair["archived_r_sft_condition"])}
of pair decisions with a decisive reversal of the prior.
Section S12 of the Supplementary Information reports regret, support and intervals across the departure groups.
""")
    put(generated, "revision-abstract.tex", fr"""
\newcommand{{\RevisionAbstractResult}}{{In the identity protocol, the solvent-only prior
reached {pct(prior[1])} best-solvent hit, compared with 73.30\% for condition-retrieval
SFT and {pct(random_scores[1])} for uniform random choice.}}
""")
    put(generated, "revision-conclusion.tex", fr"""
The solvent-only prior recovered much of the measured preference, reaching
{pct(prior[1])} best-solvent hit in the identity cohort. Condition-retrieval
SFT recovered some best choices where the prior missed. The size,
source and matched-measurement controls qualify the original comparison
with property predictors.
""")
    put(generated, "revision-methods-summary.tex", r"""
The solvent-only prior assigns a single score to each solvent by fitting a
ridge-regularized Bradley--Terry model \citep{bradley1952} to decisive
training comparisons. Validation and test measurements were excluded from
this fit. Uniform random choice assigns equal probability to each allowed
pair label or first-ranked candidate. We compute the expected accuracy
and regret exactly. The Supplementary Information details these baselines
and the training-size, matched-measurement and source-separated controls.
""")
    departure_rows = []
    for r in departures:
        metric = r["metric"]
        delta = [fmt(r[k], metric, signed=True) for k in ("llm_minus_prior", "delta_ci_low", "delta_ci_high")]
        departure_rows.append([
            PRETTY_SLICES[r["slice"]], METRIC_NAMES[metric], r["queries"], r["solutes"],
            fmt(r["solvent_prior"], metric), fmt(r["uniform_random"], metric), fmt(r["archived_r_sft_condition"], metric),
            f"{delta[0]} [{delta[1]}, {delta[2]}]",
        ])
    departure_table = longtable(
        ["Group", "Metric", "$q$", "Solutes", "Prior", "Random", "R-SFT", r"$\Delta$ [95\% CI]"],
        departure_rows, "@{}llrrrrrr@{}", "tab:si-revision-departures",
        "Original identity condition-retrieval SFT, uniform random choice and solvent-only prior. "
        "Accuracy and hit are in percent, their differences are in percentage points, and regret and "
        "its difference are in dex. Differences are R-SFT minus prior. The interval resamples paired solutes "
        "after averaging the three archived seeds. Group-wise estimates are exploratory.",
    )
    cls = lambda r: r["chemical_class"].replace("_", " ").capitalize()
    all_chemistry = select(chemistry, role="all", chemical_class="all")
    best_solvents = sorted(
        (r for r in chemistry if r["role"] == "measured_best_solvent"),
        key=lambda r: (-int(r["tail_queries"]), r["chemical_class"]),
    )
    model_solvents = sorted(
        (r for r in chemistry if r["role"] == "model_selected_solvent_any_seed"),
        key=lambda r: (-int(r["tail_queries"]), r["chemical_class"]),
    )
    halogenated = select(chemistry, role="model_selected_solvent_any_seed", chemical_class="halogenated")
    total = int(all_chemistry["ranking_queries"])
    tail_count = int(all_chemistry["tail_queries"])
    tail_rate = int(all_chemistry["tail_prior_miss_queries"]) / tail_count
    overall_rate = int(all_chemistry["prior_miss_queries"]) / total
    best_examples = ", ".join(f"{cls(r).lower()} ({r['tail_queries']})" for r in best_solvents[:3])
    selected_examples = ", ".join(f"{cls(r).lower()} ({r['tail_queries']})" for r in model_solvents[:3])
    group_order = sorted(
        (r for r in chemistry if r["role"] == "solute_functional_group"),
        key=lambda r: (-int(r["tail_queries"]), r["chemical_class"]),
    )
    groups = ", ".join(f"{cls(r).lower()} ({r['tail_queries']})" for r in group_order[:3])
    put(generated, "revision-chemistry-summary.tex", fr"""
The {tail_count} rankings in the highest-regret decile covered
{all_chemistry["tail_solutes"]} held-out solutes. The most frequent classes
of measured best solvents were {esc(best_examples)}. The leading classes
among the solvents selected by any of the three model seeds were
{esc(selected_examples)}. The most frequent solute functional groups
were {esc(groups)}. Among the {halogenated["tail_queries"]} questions in
which a seed selected a halogenated solvent, covering
{halogenated["tail_solutes"]} solutes, the solvent prior missed in
{halogenated["tail_prior_miss_queries"]}. Across all classes, the solvent prior missed in
{all_chemistry["tail_prior_miss_queries"]} of the {tail_count} tail questions
({pct(tail_rate)}), compared with {pct(overall_rate)} of all {total}
ranking questions counted once each. Figure~\ref{{fig:cases}} shows class
counts and prior misses. Overlapping classes and solvent frequencies in
the archive affect these counts. The Supplementary Information reports
each class's support in the full set and in the high-regret tail.
""")
    chemistry_plot(chemistry, source / "figures")
    chem_rows = []
    role_names = {
        "all": "Overall", "measured_best_solvent": "Measured best",
        "model_selected_solvent_any_seed": "Selected",
        "solute_functional_group": "Solute",
    }
    for row in chemistry:
        chem_rows.append([
            role_names[row["role"]], esc(cls(row)), row["ranking_queries"], row["ranking_solutes"],
            row["tail_queries"], row["tail_solutes"], row["tail_prior_miss_queries"],
            f'{float(row["tail_mean_query_regret_dex"]):.3f}' if row["tail_mean_query_regret_dex"] else "---",
        ])
    chemistry_table = longtable(
        ["Role", "Class", "All $q$", "All sol.", "Tail $q$", "Tail sol.", "Tail misses", "Mean dex"],
        chem_rows, "@{}llrrrrrr@{}", "tab:si-revision-chemistry",
        "Chemical classes in the original ranking cohort and the high-regret tail. Classes may overlap. "
        "A question is counted once per class if any measured maximum or valid first choice across seeds "
        "belongs to that class. Tail misses are solvent-prior first choices outside the 0.1-dex best set.",
    )

    supplemental = r"""
\subsection{DOI overlap and the solvent-only reference}
""" + source_table + r"""

A Bradley--Terry model \citep{bradley1952} fits one logit score per canonical
solvent from the original, full training measurement bank in each protocol.
The observations are all within-block decisive comparisons. Each measured
difference must exceed 0.1 dex in absolute value. The objective sums the
negative log likelihood of the measured wins plus one-half the squared
norm of the score vector. A held-out solvent absent from the fit receives a
zero score. Equal scores are ordered lexically by canonical solvent SMILES.
The prior predicts one winner in a pair and sorts all candidates for a rank
decision. Uniform random pair prediction assigns one-third probability to
A, B and TIE. The expected ranking hit is the fraction of candidates within
0.1 dex of the measured maximum and the expected regret is that maximum
minus the mean candidate value.

For pairs we stratified by agreement with the prior, decisive reversal of
the prior, and measured tie. Rankings were stratified by whether the prior's
first choice was within 0.1 dex of the measured maximum. A second ranking
stratification finds any inversion of a measured pair separated by more
than 0.1 dex within the prior's full ranking. Metrics are recomputed within
each group and averaged by question, condition and solute. A prior-miss
slice is selected by the baseline's error, and a paired comparison within it
therefore quantifies recovery on those difficult decisions. The random
reference helps interpret any gains from the zero baseline on this slice.

""" + departure_table + r"""

\subsection{Chemistry of largest-regret rankings}
We sorted all 1,457 ranking questions by mean measured regret across seeds
17, 42 and 2026 and broke ties by query ID. The tail contains the first
146 questions. For each tail question we counted solute functional groups,
solvent classes for the exact measured maximum and solvent classes for
the union of all three valid model first choices. The SMARTS definitions
are in \path{configs/error_analysis.yaml}. Labels overlap within each role.
The class counts describe empirical support and the held-out decisions.
The selected resveratrol example remains in the original case inventory.

""" + chemistry_table
    property_path = evidence / "property_departures.csv"
    if property_path.is_file():
        property_rows = []
        for row in read_csv(property_path):
            metric = row["metric"]
            render = lambda col: fmt(row[col], metric)
            signed = lambda col: fmt(row[col], metric, signed=True)
            property_rows.append([
                {"lightgbm": "LightGBM", "chemprop": "Chemprop"}[row["method"]],
                PRETTY_SLICES[row["slice"]], METRIC_NAMES[metric], row["queries"], row["solutes"],
                render("solvent_prior"), render("property_value"),
                f'{signed("property_minus_prior")} [{signed("delta_ci_low")}, {signed("delta_ci_high")}]',
            ])
        if property_rows:
            supplemental += "\n\n" + longtable(
                ["Model", "Group", "Metric", "$q$", "Solutes", "Prior", "Model", r"$\Delta$ [95\% CI]"],
                property_rows, "@{}lllrrrrr@{}", "tab:si-revision-property-departures",
                "New full-identity property fits compared with the same prior by departure slice. "
                "The mean is across seeds 17, 42 and 2026. Units and interval construction follow "
                "Table~\\ref{tab:si-revision-departures}.",
            )
    return supplemental


PROPERTY_LABELS = {
    "identity_full": "Full identity",
    "identity_matched": "Matched measurements",
    "identity_732": "Random 732 training solutes",
    "identity_random730": "Random 730 training solutes",
    "identity_scaffold730": "Scaffold-excluded 730",
    "identity_purged_doi": "Identity, test DOIs purged",
    "random_condition": "Random condition groups",
    "doi_group": "DOI groups",
}
PROPERTY_NAMES = {"lightgbm": "LightGBM", "chemprop": "Chemprop"}
PROPERTY_METRICS = ("pair_accuracy", "top1", "rank_regret")
QWEN_SEEDS = (17, 42, 2026)


def fit_results(row_group):
    return [row_group[name]["mean"] for name in PROPERTY_METRICS]


def span(numbers):
    lo, hi = min(numbers), max(numbers)
    return f"{lo:,}" if lo == hi else f"{lo:,}--{hi:,}"


def row_groups(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["cohort"], row["method"]), {})[row["metric"]] = row
    return groups


def property_outputs(generated, allow_partial=False):
    folder = RESULTS / "revision/property"
    summary = row_groups(read_csv(folder / "summary.csv"))
    status = read_json(folder / "status.json")
    if not allow_partial and status["complete_jobs"] != status["expected_jobs"]:
        raise ValueError(f"Property run groups are incomplete: {status}")
    cohorts = read_csv(folder / "cohorts.csv")
    metrics = read_csv(folder / "metrics.csv")
    tables = []
    main_rows = []
    for cohort, label in PROPERTY_LABELS.items():
        training = [r for r in cohorts if r["cohort"] == cohort and r["role"] == "train"]
        for method, name in PROPERTY_NAMES.items():
            group = summary.get((cohort, method))
            if group is None:
                continue
            seeds = group["pair_accuracy"]["n_seeds"]
            suffix = f" ({seeds} seeds)" if seeds != "3" else ""
            main_rows.append([
                label, name + suffix, span([int(r["records"]) for r in training]), *triple(*fit_results(group)),
            ])
    put(generated, "revision-training-table.tex", table(
        ["Training or split", "Model", "Train records", r"Pair acc. (\%)", r"Hit (\%)", "Regret (dex)"],
        main_rows, "@{}llrrrr@{}", "tab:revision-training",
        "Revision property controls. Identity rows use the original common held-out questions. "
        "The random-condition and DOI splits have their own held-out questions. "
        "Values average the training and, where applicable, subsampling seeds. "
        "Per-seed scores, split overlap and denominators are in the Supplementary Information.",
    ))

    def score(cohort, method, metric):
        return summary[(cohort, method)][metric]

    full = score("identity_full", "chemprop", "top1") if ("identity_full", "chemprop") in summary else None
    matched = score("identity_matched", "chemprop", "top1") if ("identity_matched", "chemprop") in summary else None
    if full and matched:
        d = float(matched["mean"]) - float(full["mean"])
        tables.append(fr"""
The matched records comprise 24,632 unique candidate measurements underlying
the 10,000 directly supervised questions. In the revision fits, Chemprop's
best-solvent hit changed by {fmt(d, "top1", signed=True)} percentage points
from {pct(full["mean"])} on the full bank to {pct(matched["mean"])} with
matched records. The comparison holds the measurement identifiers constant
between direct SFT supervision and the matched property fit. The original
language adapter had a pretrained backbone and condition retrieval could
access the complete bank.
""")
    if ("identity_full", "lightgbm") in summary and ("identity_matched", "lightgbm") in summary:
        full_scores = fit_results(summary["identity_full", "lightgbm"])
        matched_scores = fit_results(summary["identity_matched", "lightgbm"])
        delta = float(matched_scores[1]) - float(full_scores[1])
        tables.append(fr"""
In the matched LightGBM fits, best-solvent hit changed by
{fmt(delta, "top1", signed=True)} percentage points and regret changed
from {float(full_scores[2]):.3f} to {float(matched_scores[2]):.3f} dex.
Comparing the ordinary SFT system with matched property models also
avoids access to extra retrieval records at inference. A common target
and supervision-budget curve would further help quantify architecture,
pretraining and compute contributions.
""")
    if ("identity_scaffold730", "lightgbm") in summary and ("identity_random730", "lightgbm") in summary:
        random_row = score("identity_random730", "lightgbm", "top1")
        scaffold_row = score("identity_scaffold730", "lightgbm", "top1")
        random_pair = score("identity_random730", "lightgbm", "pair_accuracy")
        filtered_pair = score("identity_scaffold730", "lightgbm", "pair_accuracy")
        random_regret = score("identity_random730", "lightgbm", "rank_regret")
        filtered_regret = score("identity_scaffold730", "lightgbm", "rank_regret")
        tables.append(fr"""
The 732-solute subsamples estimate the effect of reducing the training
bank within the identity protocol. For LightGBM, matching the number of
training identities at 730 and excluding training scaffolds seen among
the test solutes changed best-solvent hit from {pct(random_row["mean"])}
to {pct(scaffold_row["mean"])}. Pair accuracy changed from
{pct(random_pair["mean"])} to {pct(filtered_pair["mean"])} and regret from
{float(random_regret["mean"]):.3f} to {float(filtered_regret["mean"]):.3f} dex.
This comparison keeps the curation rules and validation cohort fixed. The sampled banks differ in their number
and composition of measurements and in the chemical groups retained.
""")
    if ("random_condition", "lightgbm") in summary and ("doi_group", "lightgbm") in summary:
        random_row = score("random_condition", "lightgbm", "top1")
        doi_row = score("doi_group", "lightgbm", "top1")
        text = fr"""
LightGBM best-solvent hit was {pct(random_row["mean"])} on randomly assigned
condition groups and {pct(doi_row["mean"])} on the DOI-grouped split.
Whole physical conditions were retained so that every decision had
comparable measured candidates. These splits evaluate different questions
and permit solute overlap. """
        if ("identity_purged_doi", "lightgbm") in summary and ("identity_full", "lightgbm") in summary:
            purge = score("identity_purged_doi", "lightgbm", "top1")
            full_lightgbm = score("identity_full", "lightgbm", "top1")
            text += fr"""
Removing the test DOIs from both identity development roles kept the
same test questions and changed LightGBM best-solvent hit from
{pct(full_lightgbm["mean"])} to {pct(purge["mean"])}. This also reduced
the number of development measurements.
"""
        else:
            text += "\n"
        tables.append(text)

    put(generated, "revision-training-main.tex", "\n\n".join(tables))

    inventory_rows = []
    for cohort, label in PROPERTY_LABELS.items():
        for role in ("train", "val", "test"):
            rows = [r for r in cohorts if r["cohort"] == cohort and r["role"] == role]
            if not rows:
                continue
            integers = lambda name: span([int(float(r[name])) for r in rows if r[name]]) if all(r[name] for r in rows) else "---"
            pair, rank = (integers(k) for k in ("test_pairs", "test_rankings")) if role == "test" else ("---", "---")
            inventory_rows.append([label, role, *(integers(key) for key in ("records", "solutes", "dois", "scaffolds")), pair, rank])
    cohort_table = longtable(
        ["Cohort", "Role", "Records", "Solutes", "DOIs", "Scaffolds", "Pair $q$", "Rank $q$"],
        inventory_rows, "@{}llrrrrrr@{}", "tab:si-revision-cohorts",
        "Revision cohort sizes. Ranges summarize the three training subsets where the solutes were subsampled. "
        "Test question counts follow the 32-per-solute pair cap and retain every eligible ranking.",
    )
    seed_rows = []
    for cohort, label in PROPERTY_LABELS.items():
        for method, name in PROPERTY_NAMES.items():
            for seed in QWEN_SEEDS:
                by_metric = {r["metric"]: r for r in metrics if r["cohort"] == cohort and r["method"] == method and int(r["seed"]) == seed}
                if not by_metric:
                    continue
                seed_rows.append([label, name, seed, *triple(*(by_metric[m]["value"] for m in PROPERTY_METRICS)),
                                  by_metric["pair_accuracy"]["solutes"], by_metric["top1"]["solutes"]])
    fits_table = longtable(
        ["Cohort", "Model", "Seed", r"Acc. (\%)", r"Hit (\%)", "Regret", "Pair solutes", "Rank solutes"],
        seed_rows, "@{}llrrrrrr@{}", "tab:si-revision-property-seeds",
        "Property controls by seed. Regret is in dex. The identity cohorts share validation and test solute assignments "
        "except that the test-DOI purge can remove validation records. Separate random and DOI splits use different "
        "candidate sets from identity.",
    )
    overlap_rows = []
    split_overlaps = read_csv(folder / "split_overlap.csv")
    for cohort, label in PROPERTY_LABELS.items():
        for field in ("source_doi", "solute_id", "leakage_group", "scaffold_group"):
            rows = [r for r in split_overlaps if r["cohort"] == cohort and r["left_role"] == "train"
                    and r["right_role"] == "test" and r["identifier"] == field]
            if not rows:
                continue
            overlap_rows.append([
                label, esc(field.replace("_", " ")), span([int(r["shared_ids"]) for r in rows]),
                span([int(r["right_records_shared"]) for r in rows]),
                span([int(r["right_records_total"]) for r in rows]),
            ])
    overlap_table = longtable(
        ["Cohort", "Key", "Shared keys", "Test records shared", "Test records"],
        overlap_rows, "@{}llrrr@{}", "tab:si-revision-property-overlap",
        "Training/test overlap for publisher and molecular identifiers in the revision controls. "
        "The full role-wise audit and split manifest are supplied as CSV files.",
    )

    return r"""
\subsection{Matched measurements, training size and source separation}
The matched-supervision property fits use the union of candidate
measurement record IDs in the original 10,000 training questions, retaining
each of the 24,632 records once. This matches the recorded information
underlying the supervised decisions. Direct SFT sees categorical decisions
derived from the measurements, while property models see numeric
$\logx$. We also preserve the original validation and measured test views.
Differences in target format, pretraining, and access to training
retrieval evidence remain part of the comparison.

For the 732-solute control, we selected identities without replacement
from the 1,140 original identity training solutes, using a stable
hash of each seed and solute ID. All records for a selected solute were
retained. For the 730-solute scaffold-exclusion control, we kept the
original identity training solutes whose scaffolds were absent from
the protected test. The random 730-solute fits use the same hash-sampling
procedure as the 732-solute fits. These two 730-solute arms use the same
identity curation and validation cohort.

The random split assigns complete solute--DOI--temperature conditions
with a fixed hash. The DOI split assigns complete publications. Both use
the same approximate 80/10/10 allocation based on each group's
measurement count and the seed 20261025. Intact conditions keep
candidate measurements together. Both may share solutes across roles.
The identity DOI purge instead removes all measurements from test DOIs
in the identity training and validation roles and keeps the test
untouched. Table~\ref{tab:si-revision-property-overlap} reports the
observed sharing for all comparison splits.

Property models were newly fitted in the revision using the original
model configurations and the validation stopping rules described in
Section S3. These are measured results from the new runs. The original
results remain in Section S7. We report seed estimates for the new
controls, which use the original test outcomes only for scoring after
configuration and training.
""" + "\n\n" + "\n\n".join((cohort_table, overlap_table, fits_table))


def qwen_values(result):
    scores = result["by_task"]
    return [scores["pair"]["pair_accuracy"], scores["rank"]["top1"], scores["rank"]["regret"]]


def averaged_triple(results):
    return [mean(values) for values in zip(*(qwen_values(result) for result in results), strict=True)]


def fit_key(cohort, seed):
    return f"identity_{cohort}_{seed}"


def qwen_outputs(generated, allow_partial=False):
    path = ROOT / QWEN_RUNS / "summary.json"
    if not path.is_file():
        path = QWEN_RESULTS / "summary.json"
    runs = read_json(path) if path.is_file() else {}
    full_outputs = {"raw", "canonical", "raw_agreement", "canonical_agreement",
                    "ensemble_agreement", "consistency_accuracy"}
    full = [run for seed in QWEN_SEEDS if full_outputs <= (run := runs.get(fit_key("full", seed), {})).keys()]
    smaller = [run for seed in QWEN_SEEDS if "raw" in (run := runs.get(fit_key("732", seed), {}))]
    if not allow_partial and (len(full), len(smaller)) != (3, 3):
        raise ValueError(f"Expected three completed Qwen fits in each arm, got {len(full)} and {len(smaller)}")
    if not full:
        audit = canonical_audit_count()
        note = r"""
The original Qwen adapter weights are unavailable. The input control
uses the same public Qwen tokenizer and condition retriever without
requiring the original adapter."""
        if audit:
            note += fr"""
All {audit:,} pairs across equivalent SMILES and reversed candidate orders
on the 512-question subset had identical canonical prompts and matching
candidate identity mappings. The structural control establishes
input invariance under these transformations."""
        put(generated, "revision-consistency-summary.tex", note)
        return ""
    raw, canonical = (averaged_triple([row[method] for row in full]) for method in ("raw", "canonical"))
    canonical_equiv = mean(row["canonical_agreement"]["equivalent_smiles/rank"]["top1_agreement"] for row in full)
    canonical_order = mean(row["canonical_agreement"]["candidate_order/rank"]["top1_agreement"] for row in full)
    raw_equiv = mean(row["raw_agreement"]["equivalent_smiles/rank"]["top1_agreement"] for row in full)
    ensemble_ag = mean(row["ensemble_agreement"]["rank"]["top1_agreement"] for row in full)
    subset_raw = averaged_triple([r["consistency_accuracy"]["raw"] for r in full])
    subset_canon = averaged_triple([r["consistency_accuracy"]["canonical"] for r in full])
    ensemble = averaged_triple([r["consistency_accuracy"][mode] for r in full for mode in ("ensemble_first", "ensemble_second")])
    subject = "new RTX 3090 fits" if len(full) != 1 else "new RTX 3090 fit"
    put(generated, "revision-consistency-summary.tex", fr"""
For the {len(full)} {subject}, the original and transformed inputs produced
identical canonical prompts after retrieval ({canonical_audit_count():,}
transformed prompt pairs in the input audit). With the existing invalid-output
penalties, first-choice agreement was {pct(canonical_equiv)} for equivalent
SMILES and {pct(canonical_order)} for reversed options. On the full test view,
best-solvent hit was {pct(raw[1])} for raw input and
{pct(canonical[1])} for canonical input. On the 512-question subset, independent
five-view ensembles agreed on the first choice in {pct(ensemble_ag)} of
rankings. Raw input and its equivalent-SMILES variant agreed in
{pct(raw_equiv)} of rankings from the same revision fits. Subset best-solvent
hit was {pct(subset_raw[1])} for raw input, {pct(subset_canon[1])} for canonical
input and {pct(ensemble[1])} averaged across the two ensembles. The
Supplementary Information reports the complete comparison.
""")
    performance_rows = []
    for label, group, mode in (
        ("Full identity, raw", full, "raw"), ("Full identity, canonical", full, "canonical"),
        ("732 identity solutes, raw", smaller, "raw"),
    ):
        for row in group:
            performance_rows.append([label, row["seed"], *triple(*qwen_values(row[mode]))])
    matched_seeds = {r["seed"] for r in full} & {r["seed"] for r in smaller}
    if matched_seeds:
        full_values, smaller_values = (
            averaged_triple([r["raw"] for r in group if r["seed"] in matched_seeds])
            for group in (full, smaller)
        )
        with (generated / "revision-training-main.tex").open("a", encoding="utf-8") as handle:
            handle.write(fr"""

For the new RTX 3090 Qwen fits, the full-bank and 732-solute models retained
the 10,000-question budget per fit. Their best-solvent hit rates were
{pct(full_values[1])} and {pct(smaller_values[1])}, respectively. The 732-solute control
changes the training question distribution and retrieval bank together.
The Supplementary Information gives each seed's pair accuracy, hit rate
and regret.
""")
    train_table = longtable(
        ["Revision arm", "Seed", r"Pair accuracy (\%)", r"Best hit (\%)", "Regret (dex)"],
        performance_rows, "@{}lrrrr@{}", "tab:si-revision-qwen-training",
        "Revision mixed-retrieval Qwen evaluated with condition retrieval on the common 4,546 identity test questions. "
        "Canonical input uses the same newly fitted adapter as raw input and remaps predictions to original candidate identities.",
    )
    subset_rows, agreement_rows = [], []
    names = {"raw": "Raw", "canonical": "Canonical", "ensemble_first": "Ensemble 1", "ensemble_second": "Ensemble 2"}
    for row in full:
        for mode, name in names.items():
            subset_rows.append([name, row["seed"], *triple(*qwen_values(row["consistency_accuracy"][mode]))])
        for mode in ("raw", "canonical", "ensemble"):
            test_pairs = (
                [("Random-bank replicates", row["ensemble_agreement"]["pair"], row["ensemble_agreement"]["rank"])]
                if mode == "ensemble" else [
                    (shown, row[f"{mode}_agreement"][variant + "/pair"], row[f"{mode}_agreement"][variant + "/rank"])
                    for variant, shown in (("candidate_order", "Reversed options"), ("equivalent_smiles", "Equivalent SMILES"))
                ]
            )
            for label, pair, rank in test_pairs:
                agreement_rows.append([mode.capitalize(), row["seed"], label,
                                       pct(pair["exact_agreement"]), pct(rank["exact_agreement"]),
                                       pct(rank["top1_agreement"])])
    subset_table = longtable(
        ["Input", "Seed", r"Pair accuracy (\%)", r"Best hit (\%)", "Regret (dex)"],
        subset_rows, "@{}lrrrr@{}", "tab:si-revision-qwen-subset",
        "Decision quality on the fixed 512-question consistency subset. The two ensembles each pool five graph-equivalent strings.",
    )
    agreement_table = longtable(
        ["Input", "Seed", "Transformation", "Pair agreement", "Full rank", "First choice"],
        agreement_rows, "@{}lrllll@{}", "tab:si-revision-qwen-agreement",
        "Decision agreement on the 512-question subset. Ranking scores distinguish complete agreement from first-choice "
        "agreement. Invalid outputs count as disagreements. Canonicalized equivalent prompts reuse the same greedy decode.",
    )
    return r"""
\subsection{RTX 3090 refits and input controls}
The original learned weights were unavailable for the revision. We
downloaded the same public Qwen revision and fitted new adapters on a
single RTX 3090. The full and 732-solute arms use the same revision
training schedule and backbone, with 625 optimizer updates and validation checks every 125 updates.
Checkpoint selection uses validation teacher-forced loss. Greedy
generation used a nominal batch size of 12 throughout the revision
and four in the original runs. A short development-only check found
that batch size could change some decoded answers, so the fixed
batch setting forms part of the reporting scope of each experiment.
The original RTX 4090 results remain listed in Section S7. The refits
are new experiments on an existing benchmark.

For canonical inference, structures are converted to canonical isomeric
SMILES and candidates are sorted by canonical identity before retrieval
and prompt construction. The predictor's option labels are mapped
back to the original candidate identities. The prompt comparison on
the fixed 512-question subset checks both equivalent SMILES and candidate
order. We reuse the greedy decision for identical canonical prompts.
This evaluates the deterministic interface under the stored validity
rules. Accuracy is evaluated against the same measured targets.

For aggregation, we independently construct two groups of five
graph-equivalent randomized SMILES representations. Valid pair answers
are pooled by plurality. Valid rankings are pooled by mean rank position.
We break ties by a fixed solvent identity and place the pair TIE label
after equally voted solvent identities. An ensemble requires at least three valid responses among its five
views. We apply the original invalid-output penalties when fewer than
three responses are valid. The vote rule and subset are fixed before scoring.
""" + "\n\n" + "\n\n".join((train_table, subset_table, agreement_table))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Revision LaTeX source directory")
    parser.add_argument("--preview", action="store_true", help="Build interim assets while runs are still in progress")
    args = parser.parse_args()
    source = args.source
    generated = source / "generated"
    plot_style()
    put(generated, "contrasts.tex", contrasts())
    put(generated, "revision-resources.tex", resources(source))
    workflow(source / "figures")
    contrasts_plot(source / "figures")
    evidence = RESULTS / "revision/evidence" / "performance.csv"
    if evidence.is_file():
        supplemental = [evidence_outputs(source, generated)]
    elif args.preview:
        supplemental = []
        for name in ("source-summary", "baseline-summary", "chemistry-summary", "methods-summary", "conclusion", "quarantine", "solvent-support"):
            put(generated, f"revision-{name}.tex", "% In-progress preview.")
        put(generated, "revision-abstract.tex", r"\newcommand{\RevisionAbstractResult}{}")
    else:
        raise FileNotFoundError(evidence)
    property_summary = RESULTS / "revision/property/summary.csv"
    if property_summary.is_file():
        supplemental.append(property_outputs(generated, args.preview))
    elif args.preview:
        put(generated, "revision-training-main.tex", "% In-progress preview.")
        put(generated, "revision-training-table.tex", "% In-progress preview.")
    else:
        raise FileNotFoundError(property_summary)
    supplemental.append(qwen_outputs(generated, args.preview))
    put(generated, "revision-si.tex", "\n\n".join(supplemental) or "% In-progress preview.")


if __name__ == "__main__":
    main()
