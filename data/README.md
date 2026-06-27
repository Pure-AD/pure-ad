# Data

Benchmark data is **not** committed. Download the ADBench Classical datasets used
by the real-data experiments with:

```bash
python experiments/download_adbench.py        # 6-dataset eval set -> data/adbench6/
python experiments/download_adbench.py --all  # + all <1MB datasets -> data/adbench/
```

Each file is a NumPy `.npz` with arrays `X` (features) and `y` (0/1 labels).
The six evaluation datasets (E2–E4, E7) span prevalence 1.2%–40%:
satimage-2, thyroid, cardio, satellite, breastw, SpamBase.

Source: ADBench (Han et al., NeurIPS D&B 2022), https://github.com/Minqi824/ADBench
