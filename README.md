# LineRCA

LineRCA ranks root-cause entities for technical, non-technical, and concurrent electrical line-loss events. The implementation combines a physical and DyNOTEARS-derived graph, a graph-attention network, measurement-consistency evidence (MCE), robust individual-change evidence based on diffusion-score-matching Bayesian online change-point detection (DM-BOCD), and single-parameter adaptive evidence fusion. Conditional entity models convert cause-type scores into final entity rankings.

## Repository contents

- `model/`: preprocessing, DyNOTEARS, graph attention, MCE, DM-BOCD/BOCPD/MAD evidence, fusion, training, and entity localization.
- `simulation/`: IEEE 33-bus pandapower benchmark generation and validation.
- `metrics/`: PR@K, MAP@K, MRR, and NDCG@K.
- `analysis/`: depth, ablation, detector, sensitivity, and figure scripts.
- `data/`: source inputs and generated technical, non-technical, and mixed-cause benchmarks.
- `CODEBOOK.md`: English definitions, units, category mappings, indicators, and sentinel values.

## Public input data

- Primary measured load profiles: https://www.kaggle.com/datasets/trnderenergikraft/grid-loss-time-series-dataset
- External reference only: https://www.kaggle.com/datasets/galaxycluster/grid-loss-data-set
- External reference only: https://www.kaggle.com/datasets/zoya77/electrical-grid-operational-data-for-loss-analysis

The generated benchmark uses `pandapower.networks.case33bw`. The committed `split` column defines chronological training, validation, and test subsets and must not be randomly reassigned.

## Tested environment

Microsoft Windows 25H2 (build 26200), Intel Core i9-13900HX, 32 GB RAM, NVIDIA RTX 4080 Laptop GPU (12 GB), Python 3.9.25, and PyTorch 2.7.1 with CUDA 11.8.

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Generate the benchmark

Place `train.csv` and `test.csv` in `data/`, then run:

```bash
python -m simulation.generate_pandapower_datasets --samples 6000 --output-dir data/simulated_pandapower_v2
```

The command writes three CSV files, `manifest.json`, and `quality_report.json`.

## Main experiments

```bash
python -m model.run_gat_entity_localization --dataset mixed --layers 2 --rce-method dm_bocd --seed 42
python -m model.run_gat_entity_localization --dataset technical --layers 2 --rce-method dm_bocd --seed 42
python -m model.run_gat_entity_localization --dataset non_technical --layers 2 --rce-method dm_bocd --seed 42
```

Outputs are written to `results/gat_entity_localization/`; epoch logs are written to `logs/`.

## Network depth

```bash
python -m model.run_gat_entity_localization --dataset mixed --layers 1 --seed 42
python -m model.run_gat_entity_localization --dataset mixed --layers 2 --seed 42
python -m model.run_gat_entity_localization --dataset mixed --layers 3 --seed 42
```

## Component ablations

```bash
python -m model.run_gat_entity_localization --dataset mixed --ablation no_gat --seed 42
python -m model.run_gat_entity_localization --dataset mixed --ablation no_dynotears --seed 42
python -m model.run_gat_entity_localization --dataset mixed --ablation no_rce --seed 42
python -m model.run_gat_entity_localization --dataset mixed --ablation no_aef --seed 42
```

`no_rce` removes the robust change-evidence branch. `no_aef` replaces learned fusion with equal weighting.

## Detector comparison

```bash
python -m model.run_gat_entity_localization --dataset mixed --rce-method dm_bocd --seed 42
python -m model.run_gat_entity_localization --dataset mixed --rce-method bocd --seed 42
python -m model.run_gat_entity_localization --dataset mixed --rce-method mad --seed 42
```

## Implemented method

1. Training observations estimate robust scalers and the DyNOTEARS graph.
2. Physical and learned dynamic edges define graph-attention propagation.
3. GAT and MCE logits are averaged into propagation/consistency evidence.
4. DM-BOCD produces robust directional change evidence; BOCPD and MAD are controlled alternatives.
5. A learned scalar `gamma` computes `gamma * change + (1-gamma) * propagation`.
6. ExtraTrees models trained only on the training subset estimate `P(entity | cause type)`.
7. Final scores are `P(cause type) * P(entity | cause type)`.

## Reproducibility controls

- Simulation seed: `20260806`.
- Model seed: `42` unless overridden.
- Chronological splits are stored in the datasets.
- Scalers, DyNOTEARS, and entity localizers use no test data during fitting.
- Save command-line arguments, logs, metrics, predictions, and checkpoints with each reported run.

## Citation, license, and contributions

Citation metadata are provided in `CITATION.cff`. The software is released under the MIT License. Contributions must use English filenames, comments, documentation, field names, and categorical labels.

