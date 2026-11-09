# GridRCA: Reproducible Root-Cause Ranking for Mixed Grid Line-Loss Anomalies

## Description

GridRCA is an entity-ranking framework for identifying the initiating causes of technical, non-technical, and concurrent line-loss anomalies in distribution networks. It separates causal propagation evidence (CPE) from robust change evidence (RCE) and combines them through adaptive evidence fusion (AEF). The repository contains the English-language source code, generated benchmark data, data codebook, fixed software environment, and commands needed to reproduce the experiments reported in the accompanying PeerJ Computer Science AI Application article.

The implementation is hosted at <https://github.com/MXy1128/LineRCA>. The repository URL retains its original path, but the method and accompanying article are named **GridRCA**. A permanent archive is available at <https://doi.org/10.5281/zenodo.23943765>.

## Dataset information

### Public source data

GridRCA uses measured hourly load profiles from the following primary source:

- Grid Loss Time Series Dataset: <https://www.kaggle.com/datasets/trnderenergikraft/grid-loss-time-series-dataset>

Two additional public datasets are used only as external references for operating ranges and line-loss variation:

- Grid Loss Data Set: <https://www.kaggle.com/datasets/galaxycluster/grid-loss-data-set>
- Electrical Grid Operational Data for Loss Analysis: <https://www.kaggle.com/datasets/zoya77/electrical-grid-operational-data-for-loss-analysis>

The Kaggle datasets remain subject to their source-platform terms. Users who regenerate the benchmark should download the primary files and place `train.csv` and `test.csv` in `data/`.

### Generated benchmark

The repository includes IEEE 33-bus pandapower benchmark files in `data/simulated_pandapower_v2/`:

- `technical_line_loss.csv`: technical-only scenarios;
- `non_technical_line_loss.csv`: non-technical-only scenarios;
- `mixed_line_loss.csv`: normal, single-cause, and concurrent-cause scenarios;
- `manifest.json`: generation settings, scenario counts, and split metadata; and
- `quality_report.json`: power-flow and data-quality checks.

The benchmark contains 5,384 retained scenarios: 699 normal, 1,691 technical-only, 900 non-technical-only, and 2,094 concurrent-cause scenarios. The `split` field stores the chronological training, validation, and test assignments and must not be randomly reassigned. `CODEBOOK.md` defines all columns, units, categorical values, numeric indicators, and sentinel values in English.

## Code information

| Path | Purpose |
|---|---|
| `model/` | Data loading, preprocessing, DyNOTEARS graph learning, graph attention, CPE, RCE, AEF, entity localization, training, and evaluation |
| `simulation/` | IEEE 33-bus benchmark generation, intervention injection, feasibility checks, and quality validation |
| `metrics/` | PR@K, MAP@K, MRR, NDCG@K, and comparison-table generation |
| `analysis/` | Network-depth, component-ablation, detector-sensitivity, parameter-sensitivity, and figure scripts |
| `data/` | Public-source inputs and generated benchmark files |
| `CODEBOOK.md` | English data dictionary and categorical-value mappings |
| `requirements.txt` | Exact Python dependency versions used for the reported experiments |

The main executable entry point is `model/run_gat_entity_localization.py`. The benchmark generator is `simulation/generate_pandapower_datasets.py`.

## Requirements

### Reported computing environment

- Microsoft Windows 25H2, build 26200
- Intel Core i9-13900HX processor
- 32 GB RAM
- NVIDIA GeForce RTX 4080 Laptop GPU with 12 GB VRAM
- Python 3.9.25
- CUDA 11.8 for GPU execution

The code can run on CPU by adding `--device cpu`, although training will be slower.

### Python dependencies

The exact package versions are recorded in `requirements.txt`: PyTorch 2.7.1, NumPy 2.0.2, pandas 2.3.3, SciPy 1.13.1, scikit-learn 1.6.1, NetworkX 3.2.1, pandapower 2.13.0, Matplotlib 3.9.2, imageio 2.37.0, and tifffile 2024.8.30.

## Usage instructions

Run all commands from the repository root.

### 1. Obtain the repository

```bash
git clone https://github.com/MXy1128/LineRCA.git
cd LineRCA
```

Alternatively, download and extract the permanent archive from Zenodo.

### 2. Create the software environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Inspect the included benchmark

The publication-ready benchmark is already stored in `data/simulated_pandapower_v2/`. Check its metadata and field definitions before training:

```bash
python -c "import json; print(json.load(open('data/simulated_pandapower_v2/manifest.json', encoding='utf-8')))"
python -c "import pandas as pd; d=pd.read_csv('data/simulated_pandapower_v2/mixed_line_loss.csv'); print(d.shape); print(d['split'].value_counts())"
```

### 4. Regenerate the benchmark (optional)

Place the downloaded `train.csv` and `test.csv` files in `data/`, then run:

```bash
python -m simulation.generate_pandapower_datasets --samples 6000 --output-dir data/simulated_pandapower_v2
```

The generator uses seed `20260806` and writes the three benchmark CSV files, `manifest.json`, and `quality_report.json`.

### 5. Reproduce the main experiments

```bash
python -m model.run_gat_entity_localization --dataset mixed --layers 2 --rce-method dm_bocd --seed 42
python -m model.run_gat_entity_localization --dataset technical --layers 2 --rce-method dm_bocd --seed 42
python -m model.run_gat_entity_localization --dataset non_technical --layers 2 --rce-method dm_bocd --seed 42
```

Use `--device cpu` if CUDA is unavailable. Run `python -m model.run_gat_entity_localization --help` for all command-line options.

### 6. Reproduce the network-depth analysis

```bash
python -m model.run_gat_entity_localization --dataset mixed --layers 1 --seed 42
python -m model.run_gat_entity_localization --dataset mixed --layers 2 --seed 42
python -m model.run_gat_entity_localization --dataset mixed --layers 3 --seed 42
```

### 7. Reproduce the component-ablation analysis

```bash
python -m model.run_gat_entity_localization --dataset mixed --ablation no_gat --seed 42
python -m model.run_gat_entity_localization --dataset mixed --ablation no_dynotears --seed 42
python -m model.run_gat_entity_localization --dataset mixed --ablation no_rce --seed 42
python -m model.run_gat_entity_localization --dataset mixed --ablation no_aef --seed 42
```

`no_rce` removes the robust change-evidence branch. `no_aef` replaces adaptive fusion with equal weighting.

### 8. Reproduce the detector comparison

```bash
python -m model.run_gat_entity_localization --dataset mixed --rce-method dm_bocd --seed 42
python -m model.run_gat_entity_localization --dataset mixed --rce-method bocd --seed 42
python -m model.run_gat_entity_localization --dataset mixed --rce-method mad --seed 42
```

### 9. Locate the outputs

Each run creates a timestamped directory under `results/gat_entity_localization/`. It contains the saved command-line arguments, model checkpoint, ranking metrics, and Top-10 predictions. Epoch-level logs are written to `logs/`.

## Methodology

1. The data pipeline merges measured training and test portions chronologically, removes duplicate records, selects evenly spaced candidate timestamps, and filters invalid loads.
2. Load factors are normalized by the corresponding grid median and clipped to the supported operating range.
3. The IEEE 33-bus system receives label-independent operating variation followed by controlled technical and/or non-technical interventions.
4. AC power-flow simulation and quality checks retain feasible scenarios and record exact root-cause entities.
5. Training observations estimate robust scalers and the DyNOTEARS graph without using test data.
6. CPE represents propagation through physical and learned dynamic relations. RCE represents node-local directional change through DM-BOCD. AEF combines both evidence sources for each scenario.
7. GridRCA ranks candidate entities, and the fixed test subset is evaluated with PR@K, MAP@K, MRR, and NDCG@K.
8. Network-depth, component-ablation, and detector-comparison experiments use the same stored splits and random seed controls.

## Reproducibility controls

- Benchmark-generation seed: `20260806`.
- Model seed: `42` unless explicitly overridden.
- Chronological splits are stored in each generated dataset.
- Scalers, DyNOTEARS, and entity localizers are fitted without test data.
- Every training run records arguments, logs, metrics, predictions, and a checkpoint.
- The GitHub repository and permanent Zenodo archive provide stable access to the released code and data.

## Citations

When using this code or benchmark, cite the accompanying manuscript, **“GridRCA separates initiating causes from propagated anomalies in multivariate grid time series,”** and the archived software release at <https://doi.org/10.5281/zenodo.23943765>. Machine-readable citation metadata are provided in `CITATION.cff`.

Users must also cite the public dataset sources listed under Dataset information when those data are used or redistributed.

## License and contribution guidelines

The source code is released under the MIT License; see `LICENSE`. Third-party datasets remain governed by their original terms.

Contributions are welcome through GitHub issues and pull requests. Contributions must:

1. use English filenames, comments, documentation, data headers, and categorical labels;
2. preserve the fixed train/validation/test split and leakage controls;
3. document any new dependency or command-line option;
4. include a reproducible command and expected output location; and
5. update `CODEBOOK.md` whenever the dataset schema or category mapping changes.

