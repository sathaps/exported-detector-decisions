# exported-detector-decisions

Scripts and results for the public-data and stall studies in

> S. Alagusundaram, "Verifying the Decisions of Exported One-Class Anomaly Detectors for Industrial Edge Devices."

An exported one-class detector can reproduce its training scores and still return different labels. These scripts measure how often that happens, compare the checks that find it, and repair the exported graph. The field heartbeat trace and the field model are proprietary and are not included.

## Data

Download the three public datasets into one folder and set `P5_DATA` to it.

| Dataset | Source | Expected in the folder |
|---|---|---|
| NAB, `realKnownCause` | https://github.com/numenta/NAB | the six `.csv` files named in `common.py` |
| AI4I 2020 | https://doi.org/10.24432/C5HS5C | `ai4i2020.csv`, with the units removed from the column names (`Air temperature`, `Process temperature`) |
| SKAB | https://github.com/waico/SKAB | `skab/` (a clone of the repository) |

## Run

```
pip install -r requirements_main.txt
export P5_DATA=/path/to/data OMP_NUM_THREADS=1
python public.py ocsvm_lin,ocsvm_rbf,sgd,iforest
python public_lof.py
python stalls.py
```

| Script | Purpose |
|---|---|
| `common.py` | data, features, export, single-window inference, checks, repair |
| `public.py`, `public_lof.py` | public study, 135 detectors (Tables II to IV, Fig. 2) |
| `stalls.py` | stall and quantization study, 240 detectors (Table III) |
| `decoder_ties.py` | label at an exact tie (Table I) |
| `order_code.py` | training order, generated C code, latency |
| `micromlgen_test.py`, `micromlgen_sign.py` | generated C++ code, as produced and with the sign corrected |
| `repair_split.py` | what the repair leaves in each part of the data (run after `public.py`) |
| `check_rolling.py` | flat windows: running update against direct calculation |
| `fig_stall.py`, `figs.py` | figures |
| `summarize.py`, `sum_stalls.py` | print the counts from `results/` |

`results/` holds the output files behind the numbers in the paper.

## Notes

- Exact package versions are in `requirements_main.txt`, `requirements_newer.txt` (the repeat with the newer toolchain) and `requirements_micromlgen.txt`.
- Random seeds are 0 for the estimators and the random inputs, 1 and 2 for the stall positions, and 0 to 19 for the training orders.
- Exported models run on one window at a time. LOF is the exception: the 3,000 windows closest to the boundary run one at a time and the rest in batches.
- The rolling standard deviation is computed directly on each window, because a running update leaves small residues on flat windows.
