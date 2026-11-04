# GridRCA data codebook

Schema version: 2.0.0. Generator: `simulation/generate_pandapower_datasets.py`. Network: `pandapower.networks.case33bw`. Simulation seed: `20260806`. Bus and line indices are zero based.

## Categories

- `grid_id`: `grid1`, `grid2`, or `grid3`.
- `dataset_kind`: `technical`, `non_technical`, or `mixed`.
- `technical_root_cause`: `normal`, `overload`, `line_resistance_increase`, `low_source_voltage`, `poor_power_factor`, `reverse_power_flow`, or `topology_reconfiguration`.
- `technical_root_element_type`: `none`, `load`, `line`, `ext_grid`, or `bus`.
- `ntl_root_cause`: `normal`, `uniform_scaling`, `meter_bypass`, `peak_period_theft`, `mean_replacement`, `intermittent_dropout`, or `meter_bias`.
- `loss_type`: `normal`, `technical`, `non_technical`, or `mixed`.
- `split`: `train` (earliest 70%), `validation` (next 15%), or `test` (latest 15%).
- `root_cause`: `normal`, one active cause, or two active labels joined by `+`.

## Numeric encodings

- `technical_anomaly`: 0 = no technical cause; 1 = active technical cause.
- `ntl_anomaly`: 0 = no non-technical cause; 1 = active non-technical cause.
- `line_XX_in_service`: 0 = open/out of service; 1 = closed/in service.
- `technical_root_element_index`: -1 = not applicable; otherwise the zero-based pandapower element index.
- `ntl_root_bus`: -1 = not applicable; otherwise the zero-based bus index.
- `simulation_seed`: deterministic generator seed, not a class label.

## Main measurements

Active power and loss fields ending in `_kw` are in kW; `reactive_load_kvar` is in kvar; voltage fields ending in `_pu` are per-unit magnitudes; loading fields ending in `_pct` are percentages. `technical_severity` stores the applicable intervention parameter. `ntl_severity` is the fraction of the selected load not recorded by the meter. A zero severity denotes no active cause.

Repeated fields are `bus_XX_vm_pu`, `bus_XX_actual_load_kw`, `bus_XX_metered_load_kw`, `line_XX_loss_kw`, and `line_XX_loading_pct`. `energy_balance_residual_kw` equals `feeder_input_kw - metered_load_kw - total_loss_kw` and should be numerically close to zero.

Supplemental legend: **English data codebook defining categories, numeric indicator mappings, sentinel values, units, and repeated field patterns for the technical, non-technical, and mixed-cause GridRCA benchmark files.**

