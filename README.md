# Small language models for solvent selection

Can retrieval help a 4B language model choose among measured pure solvents for an unseen organic solute at a fixed temperature? This repository contains the study code, recorded results, and tools to reproduce the analysis.

![Graphical abstract. For unseen solutes, Qwen3-4B uses training-only evidence to compare and rank candidate solvents. Condition-aware retrieval improves best-solvent hit rate by 3.55 percentage points over structure-only retrieval on the primary test. The joint improvement criterion was unmet in both protocols.](docs/assets/readme-graphical-abstract.png)

[Results](#key-findings) · [Methods](docs/METHODS.md) · [Reproduction](#reproduce-the-study) · [Revision experiments](docs/REVISION.md)

## Key findings

Condition-aware retrieval increased the best-solvent hit rate by **3.55 percentage points** over structure-only retrieval on the same fine-tuned adapters (95% paired solute-bootstrap CI +0.98 to +6.49 pp). This was a supplementary result on the primary identity test. **Neither protocol met the prespecified joint improvement criterion** for pair accuracy and ranking regret. Equivalent SMILES representations and candidate order also changed model decisions.

Chemprop had the best point estimates on all three metrics in the primary identity protocol. For each solute, results are averaged over three fixed learning seeds.

| Method | Pair accuracy ↑ | Best-solvent hit ↑ | Ranking regret ↓ |
| :--- | ---: | ---: | ---: |
| LightGBM | 67.41% | 73.51% | 0.1429 dex |
| Chemprop | **70.13%** | **75.40%** | **0.1327 dex** |
| Ordinary SFT · no retrieval | 68.08% | 71.70% | 0.1933 dex |
| Mixed-retrieval SFT · structure retrieval | 68.57% | 69.76% | 0.1924 dex |
| Mixed-retrieval SFT · condition-aware retrieval | 69.40% | 73.30% | 0.1655 dex |

[Full metrics](results/performance.csv) · [Paired contrasts](results/identity_primary_condition_minus_structure.json) · [Decision consistency](results/consistency.csv) · [Revision results](results/revision/)

## Study design

The tasks compare two candidate solvents or rank a measured candidate set using the original log₁₀ mole-fraction solubility. The primary identity and strict scaffold protocols share a protected test cohort of **144 solutes**, with **3,089 pairwise comparisons** and **1,457 rankings** from eligible solutes. The scaffold protocol excludes development structures that share an operational scaffold with the held-out solutes.

The study compares Qwen3-4B-Instruct-2507 with and without access to retrieved training measurements, alongside LightGBM and Chemprop property predictors. Condition-aware retrieval combines solute similarity, candidate-solvent coverage, and temperature proximity. The revision adds solvent-only and random baselines, source-DOI audits, matched-supervision comparisons, and Qwen input controls. [Study methods](docs/METHODS.md) · [Revision guide](docs/REVISION.md)

## Reproduce the study

### Run the CPU software checks

Run from the repository root with Python 3.11 and `uv`. The fixture checks run without experimental data or model weights.

~~~bash
mkdir -p .tmp .cache
source scripts/env.sh
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python requirements-analysis.lock
uv pip install --python .venv/bin/python --no-deps -e .
PYTHON_BIN=.venv/bin/python bash scripts/test_unit.sh
~~~

### Rebuild the paper figures and tables

The frozen figure inputs include saved measurements, predictions, and results. The rebuild runs on CPU without querying a model.

~~~bash
.venv/bin/python scripts/prepare_figure_inputs.py
.venv/bin/python scripts/build_chemical_papers_assets.py \
  --output .tmp/rebuilt_paper_assets
.venv/bin/python scripts/verify_publication_assets.py .tmp/rebuilt_paper_assets
~~~

The recorded release checks report 73 passing software tests, 74 matching data-file hashes, 29 byte-identical paper assets, and 13 passing CLI help checks. [Release validation](reproducibility/release_validation.json) · [Paper assets](results/paper_assets/) · [Artifact scope](docs/ARTIFACTS.md)

<details>
<summary>Reconstruct the datasets and train models</summary>

~~~bash
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/reproduce_paper_data.py
~~~

The data rebuild verifies the fixed source and output hashes and reapplies the recorded curation rules. Use [requirements.lock](requirements.lock) for QLoRA with a CUDA GPU, and the separate [requirements-chemprop.lock](requirements-chemprop.lock) for Chemprop 2.3.1. The reproduction guide covers training and validation, the artifact requirements for integration tests, and the release checks for final-test evaluation. [Full reproduction guide](docs/REPRODUCTION.md)

</details>

## Explore the repository

| Path | Contents |
| :--- | :--- |
| [src/solvent_select/](src/solvent_select/) | Data curation, retrieval, training, scoring, and evaluation |
| [configs/](configs/) and [data/splits/](data/splits/) | Experiment settings and fixed solute assignments |
| [scripts/](scripts/) and [tests/](tests/) | Reproduction commands, audits, and software checks |
| [results/](results/) | Recorded metrics, figures, and revision analyses |
| [reproducibility/](reproducibility/) and [artifacts/audit/](artifacts/audit/) | Checksums, figure inputs, and audit records |

## Manuscript and upstream sources

The associated manuscript is *Small language models for solvent selection on unseen organic solutes: retrieval effects and decision reliability.*

The measurements come from [BigSolDB 2.0](https://doi.org/10.5281/zenodo.15094979) (CC BY 4.0). The Qwen3-4B-Instruct-2507 backbone is pinned to revision `cdbee75f17c01a7cc42f958dc650907174af0554` (Apache 2.0), with weights obtained separately. [Bibliography](references/bibliography.bib) · [Third-party notices](THIRD_PARTY_NOTICES.md)
