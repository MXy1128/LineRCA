# Pandapower line-loss root-cause benchmark

This directory contains 5,384-row technical, non-technical, and mixed-cause datasets generated with pandapower 2.14.10 on the IEEE 33-bus system. Each file has 241 columns and chronological train/validation/test sizes of 3,769/807/808.

- `technical_line_loss.csv`: technical interventions and normal controls.
- `non_technical_line_loss.csv`: non-technical interventions and normal controls.
- `mixed_line_loss.csv`: normal, technical-only, non-technical-only, and concurrent cases.
- `manifest.json`: generator and input metadata.
- `quality_report.json`: convergence, missingness, class, and energy-balance checks.

Labels, numeric mappings, sentinel values, units, and repeated bus/line fields are defined in the repository-level `CODEBOOK.md`. Use the committed `split` column and exclude all label, root-location, and severity columns from model input.

Reproduce the files with:

```bash
python -m simulation.generate_pandapower_datasets --samples 6000 --output-dir data/simulated_pandapower
```
