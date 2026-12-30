"""Summarize fresh runs and optionally audit saved predictions."""

import csv
import hashlib
import json
from statistics import mean, stdev

import numpy as np

from .evaluation import metrics, rank
from .protocol import GRID, METRICS, REFERENCE, SEEDS, load_index, metadata


def read_rows(path, keys):
    with path.open(encoding="utf-8", newline="") as stream:
        return {tuple(row[key] for key in keys): row for row in csv.DictReader(stream)}


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score_prediction(path, index):
    test = index["splits"] == "test"
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"], index["ids"][test], err_msg=str(path))
        np.testing.assert_array_equal(data["y"], index["labels"][test], err_msg=str(path))
        classes = data["classes"]
        np.testing.assert_array_equal(classes, np.unique(index["labels"]), err_msg=str(path))
        predicted, probabilities = data["pred"], data["prob"]
        if predicted.shape != (test.sum(),) or not np.isin(predicted, classes).all():
            raise ValueError(f"Invalid class predictions: {path}")
        if (probabilities.shape != (len(predicted), len(classes)) or not np.isfinite(probabilities).all()
                or probabilities.min() < 0 or probabilities.max() > 1):
            raise ValueError(f"Invalid probabilities: {path}")
        np.testing.assert_allclose(probabilities.sum(1), 1, atol=1e-8, rtol=0, err_msg=str(path))
        return dict(C=float(data["C"]), **metrics(data["y"], predicted, probabilities, classes))


def summarize(rows):
    """Report Table 1 as mean ± sample SD across the five full-precision scores."""
    if sorted(row["seed"] for row in rows) != list(SEEDS):
        raise ValueError("Aggregate scores require exactly seeds 0, 1, 2, 3, 4")
    summary = dict(dataset=rows[0]["dataset"], classifier=rows[0]["classifier"])
    for key in METRICS:
        values = [100 * row[key] for row in rows]
        summary[key] = f"{mean(values):.2f} ± {stdev(values):.2f}"
    return summary


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["classifier"]), []).append(row)
    return [summarize(group) for group in groups.values() if len(group) == len(SEEDS)]


def print_summary(summaries):
    if not summaries:
        return
    print("dataset classifier  " + "   ".join(f"{key:>13}" for key in METRICS))
    for row in summaries:
        print(f"{row['dataset']:9} {row['classifier']:8}  " + "   ".join(f"{row[key]:>13}" for key in METRICS))


def save_results(folder, rows):
    """Report the current invocation without reading any archived results."""
    summaries = aggregate(rows)
    write_rows(folder / "per_seed.csv", rows)
    if summaries:
        write_rows(folder / "summary.csv", summaries)
        print_summary(summaries)
    else:
        (folder / "summary.csv").unlink(missing_ok=True)


def check_run(path, row, info):
    run = json.loads(path.read_text(encoding="utf-8"))
    if any(run[key] != row[key] for key in ("dataset", "classifier", "seed")):
        raise ValueError(f"Inconsistent run identity: {path}")
    if (tuple(trial["C"] for trial in run["trials"]) != GRID
            or max(run["trials"], key=rank)["C"] != run["C"] or run["C"] != row["C"]):
        raise ValueError(f"Inconsistent validation selection: {path}")
    if any(not np.isclose(run["test"][key], row[key], rtol=0, atol=1e-12) for key in METRICS):
        raise ValueError(f"Stored scores disagree with test predictions: {path}")
    if run["code_sha256"] != info["code_sha256"][str(row["seed"])]:
        raise ValueError(f"Encoded bits differ from the reference: {path}")


def compare_reference(rows, summaries):
    expected = read_rows(REFERENCE / "per_seed.csv", ("dataset", "classifier", "seed"))
    paper = read_rows(REFERENCE / "paper.csv", ("dataset", "classifier"))
    differences = []
    for row in rows:
        dataset, head, seed = row["dataset"], row["classifier"], row["seed"]
        target = expected[dataset, head, str(seed)]
        for key in ("C", *METRICS):
            if not np.isclose(row[key], float(target[key]), rtol=0, atol=1e-12):
                differences.append(f"{dataset} {head} seed={seed} {key}: {row[key]} vs {target[key]}")
    for row in summaries:
        dataset, head = row["dataset"], row["classifier"]
        target = paper[dataset, head]
        for key in METRICS:
            if row[key] != target[key]:
                differences.append(f"{dataset} {head} {key}: {row[key]} vs {target[key]}")
    if differences:
        raise ValueError("Reproduction differences:\n" + "\n".join(differences))
    print(f"Matched {len(rows)} reference runs and {len(summaries) * len(METRICS)} five-seed paper cells.")


def verify(folder, datasets, heads, seeds, *, exact=False):
    archived = folder.resolve() == REFERENCE.resolve()
    if (archived or exact) and not (REFERENCE / "predictions").is_dir():
        raise FileNotFoundError("Extract crisphash-reference.zip into artifacts/ or use --results to check a local run.")
    rows = []
    for dataset in datasets:
        index = load_index(dataset)
        info = metadata(dataset)
        for head in heads:
            for seed in seeds:
                name = f"{dataset}_{head}_{seed}"
                path = folder / "predictions" / f"{name}.npz"
                original = REFERENCE / "predictions" / path.name
                if archived or exact:
                    if hashlib.sha256(original.read_bytes()).hexdigest() != info["prediction_sha256"][path.name]:
                        raise ValueError(f"Invalid archived predictions: {original}")
                row = dict(dataset=dataset, classifier=head, seed=seed, **score_prediction(path, index))
                if not archived:
                    check_run(folder / "runs" / f"{name}.json", row, info)
                    if exact:
                        with np.load(path, allow_pickle=False) as actual, np.load(original, allow_pickle=False) as target:
                            for field in ("pred", "prob"):
                                np.testing.assert_array_equal(actual[field], target[field], err_msg=name)
                rows.append(row)
    summaries = aggregate(rows)
    print_summary(summaries)
    if REFERENCE.is_dir():
        compare_reference(rows, summaries)
    else:
        print(f"Verified {len(rows)} local runs. No archived results were used.")
