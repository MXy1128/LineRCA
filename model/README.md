# LineRCA model implementation

The manuscript terminology is used throughout the active interface:

- **CPE**: causal propagation evidence from physical and DyNOTEARS graphs, stacked graph attention, and observable consistency features.
- **RCE**: robust change evidence. DM-BOCD is the default; BOCPD and MAD are detector-comparison alternatives.
- **AEF**: adaptive evidence fusion of CPE and RCE.

The former internal names ICD and CEAF are retained only as backward-compatible implementation wrappers. New commands and output fields use RCE and AEF.

## Files

1. `data.py` builds leakage-controlled temporal windows and the physical graph.
2. `dynotears.py` estimates the training-only dynamic causal graph.
3. `cpe.py` exposes CPE support components; `gat.py` assembles the active CPE path.
4. `rce.py` exposes DM-BOCD, BOCPD, and MAD RCE implementations.
5. `aef.py` exposes adaptive evidence fusion.
6. `preprocessing.py` and `localization.py` build entity-level evidence and rankings.
7. `run_gat_entity_localization.py` is the active training and evaluation entry point.

## Run

```bash
python -m model.run_gat_entity_localization --dataset mixed --rce-method dm_bocd
```

See the repository-level README for depth, ablation, and detector-comparison commands.
