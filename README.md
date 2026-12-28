# PHINN-SW-2

Code, held-out forecasts and manuscript for **PHINN-2: Topology-Conditioned Probabilistic Forecasting of Geomagnetic Storm Recovery in Hourly Dst**.

PHINN-2 issues 1,000-member, 168-hour ensemble forecasts of hourly Dst from 85 hours of observed Dst. It combines:

- a **severity model**: a generalized Pareto tail above 100 nT plus an empirical body, fitted to the 1957–2025 storm record;
- an **event skeleton**: the persistent troughs (≥ 15 nT) in the 0-dimensional sublevel-set persistence diagram of the storm segment, drawn at forecast time from a kernel prior given severity;
- a **conditional flow-matching generator**: Student-t base, GPD-tailed marginals, severity-equivariant scaling, and a 1-D U-Net with FiLM and DeepSets conditioning;
- a **verifier**: checks bottleneck distance to the skeleton, a physical floor, and distance from training windows, and redraws paths that fail.

The manuscript is in [`paper/PHINN-2_manuscript.pdf`](paper/PHINN-2_manuscript.pdf). Every table and figure in it is produced by `paper/build_paper.py` and `paper/make_figures.py` from the files in `results/`.

## Held-out results (five storms, 2003–2025)

| | twCRPS −100 nT | twCRPS −250 nT | storm minima covered (10–90%) |
|---|---|---|---|
| PHINN-2 | 6.38 | 0.46 | 5/5 |
| Severity only (no skeleton) | 7.33 | 0.59 | 5/5 |
| TimesFM 3.0 (zero-shot) | 19.43 | 8.12 | 4/5 |
| Analog bootstrap | 13.53 | 0.47 | 4/5 |

Scores are averaged over storms with equal weight; lower is better. Full tables, all model variants and bootstrap intervals are in the paper and in `results/scores.json`.

## Layout

```
phinn2/                 model: topology, severity, skeleton prior, flow, verifier, metrics, model variants
scripts/fit_severity.py       severity model on the training catalogue
scripts/build_training.py     training windows and skeletons (held-out exclusion zones applied)
scripts/train_arms.py         train variants A1-A7 for one seed   (scripts/train_all.sh: seeds 0-2)
scripts/forecast_heldout.py   generate SEED | score
results/                scores, verifier statistics, severity fit, SHA-256 of trained models and forecasts
results/heldout/        held-out forecast ensembles (1,000 paths x 168 h per storm, variant and seed)
paper/                  manuscript (HTML, PDF), figure and build scripts
tests/                  unit tests (pytest)
```

## Data

The data are not redistributed here. Put them under `data/`, checking each file against the SHA-256 values in `data_manifest.json`:

- `data/snapshots/kyoto_dst.parquet` and `data/snapshots/omni2_hourly.parquet`: hourly Kyoto Dst (WDC for Geomagnetism, Kyoto, doi:10.17593/14515-74000) and NASA OMNI2. Both are in the `data/snapshots/` folder of storm-catalogue-topology v1.0.0 (doi:10.5281/zenodo.24436018); `python -m phinn_sw pull` there re-pulls them.
- `data/derived/`: `storms.parquet`, `moderate_storms.csv`, `controls.parquet`, `moderate_controls.csv`, `storm_descriptors.csv` and `gate2_obm_calibration.csv`, all from the `data/` folder of the same record. (The moderate-storm and control CSVs sit in subfolders there; copy them flat into `data/derived/`.)
- `data/timesfm/`: `freeze.json`, `thresholds.json` and `paths/*.npy`, from [jaybhaduri/Timesfm-Solar-Storm-Test](https://github.com/jaybhaduri/Timesfm-Solar-Storm-Test) at commit `9c76195`.

## Reproduce

Python 3.11 on a CPU; no GPU is needed.

```bash
pip install -r requirements.txt
export PYTHONPATH=.
python scripts/fit_severity.py
python scripts/build_training.py
bash scripts/train_all.sh                    # about 4 h on 6 CPU threads
python scripts/forecast_heldout.py generate 0   # and 1, 2
python scripts/forecast_heldout.py score
python paper/make_figures.py && python paper/build_paper.py
pytest
```

To re-score the published ensembles without retraining, copy `results/heldout/*.npz` and `results/meta_seed*.json` into `outputs/heldout/` and run `python scripts/forecast_heldout.py score`.

## License

Code: [MIT](LICENSE). Data keep their providers' terms (see Data).

## Citation

Bhaduri, J., Yusuf, E., & Santra, S. PHINN-2: Topology-Conditioned Probabilistic Forecasting of Geomagnetic Storm Recovery in Hourly Dst. Manuscript submitted for publication.
