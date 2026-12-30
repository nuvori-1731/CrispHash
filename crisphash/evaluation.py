"""Train-only grid search and evaluation on the fixed test partition."""

import hashlib
import shutil
import warnings
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.svm import SVC

from .protocol import BITS, GRID, SPLITS, metadata, save_arrays, save_json


def metrics(truth, predicted, probabilities, classes):
    precision, recall, fscore, _ = precision_recall_fscore_support(
        truth, predicted, labels=classes, average="macro", zero_division=0
    )
    if len(classes) == 2:
        auc = roc_auc_score(truth == classes[1], probabilities[:, 1])
    else:
        auc = roc_auc_score(truth, probabilities, labels=classes, multi_class="ovr", average="macro")
    return dict(accuracy=float(accuracy_score(truth, predicted)), auc=float(auc),
                f1=float(fscore), precision=float(precision), recall=float(recall))


def rank(trial):
    return tuple(round(trial["validation"][key], 12) for key in ("accuracy", "f1", "auc"))


def load_codes(folder, dataset, seed, ids, allow_drift=False):
    path = folder / dataset / f"seed{seed}.npz"
    with np.load(path, allow_pickle=False) as packed:
        np.testing.assert_array_equal(packed["ids"], ids, err_msg=str(path))
        bits = packed["codes"]
    if bits.shape != (len(ids), BITS // 8) or bits.dtype != np.uint8:
        raise ValueError(f"Expected a packed uint8 code matrix: {path}")
    codes = np.unpackbits(bits, axis=1)
    digest = hashlib.sha256(codes).hexdigest()
    if digest != metadata(dataset)["code_sha256"][str(seed)]:
        message = f"{path}: code checksum differs from the paper run ({digest})"
        if not allow_drift:
            raise ValueError(message)
        warnings.warn(message)
    return codes


def feature_map(codes):
    return (2 * codes.astype(np.float64) - 1) / np.sqrt(2 * BITS)


def content_map(codes):
    """BBBP SVM doubles the 252-bit content block, not the entire modality."""
    weights = np.ones(BITS, dtype=np.float64)
    weights[504:756] = 2
    weights /= weights.sum()
    return (2 * codes.astype(np.float64) - 1) * np.sqrt(weights / 2)


def hamming_kernel(left, right, device="cpu", block_size=128, path=None):
    """Exact fraction of matching bits, without a pair-by-bit tensor."""
    import torch

    train = torch.as_tensor(right, dtype=torch.float64, device=device)
    counts = train.sum(1)[None, :]
    shape = (len(left), len(right))
    if path is None:
        output = np.empty(shape, dtype=np.float64)
    else:
        output = np.memmap(path, mode="w+", shape=shape, dtype=np.float64)
    for start in range(0, len(left), block_size):
        batch = torch.as_tensor(left[start:start + block_size], dtype=torch.float64, device=device)
        block = batch @ train.T
        block.mul_(2).sub_(batch.sum(1)[:, None]).sub_(counts).add_(BITS).div_(BITS)
        output[start:start + len(batch)] = block.cpu().numpy()
    return output


def features(codes, indices, dataset, head, device, scratch=None):
    if head == "LR":
        return {split: feature_map(codes[rows]) for split, rows in indices.items()}
    train = codes[indices["train"]]
    if dataset == "BBBP":
        right = content_map(train)
        return {split: content_map(codes[rows]) @ right.T + 0.5 for split, rows in indices.items()}
    if scratch and shutil.disk_usage(scratch).free < len(codes) * len(train) * 8:
        raise OSError(f"Insufficient disk space for the exact {dataset} kernels in {scratch}")
    result = {}
    for split, rows in indices.items():
        path = Path(scratch) / split if scratch else None
        result[split] = hamming_kernel(codes[rows], train, device, path=path)
    return result


def select_model(features_by_split, labels, head, seed):
    best_model, best_trial = None, None
    trials = []
    for penalty in GRID:
        if head == "LR":
            model = LogisticRegression(C=penalty, solver="lbfgs", max_iter=30000,
                                       tol=1e-4, random_state=seed)
        else:
            model = SVC(C=penalty, kernel="precomputed", probability=True, tol=1e-4,
                        cache_size=512, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(features_by_split["train"], labels["train"])
        validation = features_by_split["val"]
        trial = dict(C=penalty, validation=metrics(labels["val"], model.predict(validation),
                                                  model.predict_proba(validation), model.classes_))
        trials.append(trial)
        if best_trial is None or rank(trial) > rank(best_trial):
            best_trial, best_model = trial, model
    return best_model, trials


def evaluate(codes, index, dataset, seed, head, device, output, kernel_dir=None):
    indices = {split: np.flatnonzero(index["splits"] == split) for split in SPLITS}
    labels = {split: index["labels"][rows] for split, rows in indices.items()}
    storage = nullcontext()
    if kernel_dir is not None and head == "SVM" and dataset != "BBBP":
        kernel_dir.mkdir(parents=True, exist_ok=True)
        storage = TemporaryDirectory(dir=kernel_dir)
    with storage as scratch:
        matrices = features(codes, indices, dataset, head, device, scratch)
        model, trials = select_model(matrices, labels, head, seed)
        predicted = model.predict(matrices["test"])
        probabilities = model.predict_proba(matrices["test"])
        del matrices
    scores = metrics(labels["test"], predicted, probabilities, model.classes_)
    name = f"{dataset}_{head}_{seed}"
    save_arrays(output / "predictions" / f"{name}.npz", ids=index["ids"][indices["test"]],
                y=labels["test"], pred=predicted, prob=probabilities, classes=model.classes_, C=model.C)
    save_json(output / "runs" / f"{name}.json", dict(
        dataset=dataset, classifier=head, seed=seed, code_sha256=hashlib.sha256(codes).hexdigest(),
        trials=trials, C=model.C, test=scores,
    ))
    print(f"{name}: C={model.C:g}, accuracy={scores['accuracy']:.6f}, AUC={scores['auc']:.6f}", flush=True)
    return dict(dataset=dataset, classifier=head, seed=seed, C=model.C, **scores)
