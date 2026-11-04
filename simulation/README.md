# Line-loss benchmark simulation

`generate_pandapower_datasets.py` uses `pandapower.networks.case33bw()` and Newton--Raphson AC power flow to generate technical, non-technical, and mixed-cause benchmark files. Label-independent operating variation is applied before six technical and six non-technical intervention mechanisms. Meter noise is added after intervention and projected to the physically feasible energy-accounting range.

```bash
python -m simulation.generate_pandapower_datasets --samples 6000 --output-dir data/simulated_pandapower_v2
```

The fixed seed is `20260806`. Outputs include three CSV files, `manifest.json`, and `quality_report.json`. The chronological split is approximately 70% training, 15% validation, and 15% test. The benchmark is semi-synthetic and should not be described as field theft data.

