# CrispHash

Source code for **CrispHash: Cross-modal Relation-aware Simplicial Hashing for Multimodal Graph Representation**.

## Environment Setup

### 1. Create and activate a Conda environment

Use Bash on Linux. Run all commands from the repository root, which contains `crisphash/`, `splits/`, and `requirements.txt`.

```bash
conda create --name crisphash python=3.10 pip -y
conda activate crisphash
```

### 2. Install dependencies

We used [PyTorch 2.4.0](https://pytorch.org/get-started/previous-versions/#v240) with CUDA 12.1 to reproduce the CrispHash results in Table 1. For a CPU-only installation, replace `cu121` with `cpu` in the first command.

```bash
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
```

## Dataset Preparation

Keep the supplied `splits/` directory unchanged. It fixes the sample order and the train, validation, and test splits used in Table 1. The commands below use `curl` and `unzip`. Skip downloads for files already in place.

### 1. BACE and BBBP

- Download BACE and BBBP from the [pinned SGGRL revision](https://github.com/Vencent-Won/SGGRL/tree/7ece92dc6eed7c7936625c0e85e6783afe56a572/data).
- The following commands save the six original files to `data/SGGRL/data/`, preserving the two subdirectories.

```bash
rev=7ece92dc6eed7c7936625c0e85e6783afe56a572
base="https://raw.githubusercontent.com/Vencent-Won/SGGRL/$rev/data"
mkdir -p data/SGGRL/data/{bace,bbbp}
for file in bace.csv bace.txt bace/part-000000.npz \
            bbbp.csv bbbp.txt bbbp/part-000000.npz
do
  dest="data/SGGRL/data/$file"
  [ -s "$dest" ] && continue
  curl -fL --retry 3 "$base/$file" -o "$dest.part" || break
  mv "$dest.part" "$dest"
done
```

### 2. D4LA

- Download [D4LA.zip](https://modelscope.cn/datasets/iic/D4LA/resolve/master/D4LA.zip) to the repository root.
- Extract the archive under `data/`. The folders `train_images/`, `test_images/`, and `VGT_D4LA_grid_pkl/` should be directly inside `data/D4LA/`.

```bash
unzip -n D4LA.zip -d data/
```

### 3. DocLayNet

- Download [DocLayNet_core.zip](https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-doclaynet/1.0.0/DocLayNet_core.zip) and [DocLayNet_extra.zip](https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-doclaynet/1.0.0/DocLayNet_extra.zip) to the repository root.
- Extract the page images to `data/DocLayNet/PNG/` and the matching text cells to `data/DocLayNet/JSON/`. Only these two folders are needed.

```bash
mkdir -p data/DocLayNet
unzip -n DocLayNet_core.zip 'PNG/*.png' -d data/DocLayNet/
unzip -n DocLayNet_extra.zip 'JSON/*.json' -d data/DocLayNet/
```

## Running the Code

Check the raw inputs before starting a full run. Each dataset should report `match bit for bit` for the sampled graphs across all five seeds.

```bash
python -m crisphash check --device cpu
mkdir -p logs
```

Each background job runs LR and SVM with seeds `0, 1, 2, 3, 4`. On smaller machines, run one job at a time and reduce `--workers` and `CRISPHASH_BLAS_THREADS`.

### BACE and BBBP

```bash
nohup bash -ec '
  python -u -m crisphash encode --datasets BACE BBBP --workers 4 \
    --output results/molecules
  CRISPHASH_BLAS_THREADS=40 python -u -m crisphash fit --datasets BACE BBBP \
    --codes results/molecules/codes --output results/molecules
' > logs/molecules.log 2>&1 &
```

### D4LA

The `run` command encodes the pages and trains both classifiers. It uses CUDA when available and falls back to the CPU otherwise.

```bash
nohup python -u -m crisphash run --datasets D4LA --output results/D4LA \
  > logs/D4LA.log 2>&1 &
```

### DocLayNet

Encode pages in parallel on the CPU. The `fit` command uses CUDA for the SVM kernel when available. The kernel matrices alone take about 37 GiB of RAM. To store them on disk, add `--kernel-dir results/DocLayNet/kernels` to the `fit` command and allow at least 40 GiB of free disk space.

```bash
nohup bash -ec '
  python -u -m crisphash encode --datasets DocLayNet --device cpu --workers 12 \
    --output results/DocLayNet
  python -u -m crisphash fit --datasets DocLayNet \
    --codes results/DocLayNet/codes --output results/DocLayNet
' > logs/DocLayNet.log 2>&1 &
```

### Check the results

Monitor a job with `tail -f logs/DocLayNet.log`, replacing the filename as needed. Wait for each job to finish before running its verification command.

```bash
python -m crisphash verify --datasets BACE BBBP --results results/molecules
python -m crisphash verify --datasets D4LA --results results/D4LA
python -m crisphash verify --datasets DocLayNet --results results/DocLayNet
```

Each output directory contains `per_seed.csv` for individual runs and `summary.csv` for the five-seed mean ± sample standard deviation (%). We compute the sample standard deviation with divisor 4 (`ddof=1`) and round only the final percentages to two decimal places. Compare Accuracy, AUC, F1, Precision, and Recall in `summary.csv` with the **CrispHash (LR)** and **CrispHash (SVM)** columns of Table 1.

`verify` recomputes the metrics from the saved test predictions. If `artifacts/reference/` contains `paper.csv` and `per_seed.csv`, it also compares the results with the paper automatically.
