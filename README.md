# CrispHash

Source code for **CrispHash: Cross-modal Relation-aware Simplicial Hashing for Multimodal Graph Representation**.

## Environment Setup

### 1. Create and activate a Conda environment

```bash
conda create --name crisphash python=3.10 pip -y
conda activate crisphash
```

### 2. Install dependencies

```bash
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
```

## Dataset Preparation

### 1. BACE and BBBP

- Download the datasets from https://github.com/Vencent-Won/SGGRL/tree/7ece92dc6eed7c7936625c0e85e6783afe56a572/data.

### 2. D4LA

- Download the dataset from https://modelscope.cn/datasets/iic/D4LA/resolve/master/D4LA.zip.

### 3. DocLayNet

- Download the core archive from https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-doclaynet/1.0.0/DocLayNet_core.zip.
- Download the extra archive from https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-doclaynet/1.0.0/DocLayNet_extra.zip.


## Running the Code

```bash
mkdir -p logs
```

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

```bash
nohup python -u -m crisphash run --datasets D4LA --output results/D4LA \
  > logs/D4LA.log 2>&1 &
```

### DocLayNet

```bash
nohup bash -ec '
  python -u -m crisphash encode --datasets DocLayNet --device cpu --workers 12 \
    --output results/DocLayNet
  python -u -m crisphash fit --datasets DocLayNet \
    --codes results/DocLayNet/codes --output results/DocLayNet
' > logs/DocLayNet.log 2>&1 &
```
