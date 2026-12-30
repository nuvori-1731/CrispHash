import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from crisphash.evaluation import content_map, feature_map, hamming_kernel, load_codes, rank
from crisphash.protocol import BITS, DATASETS, HEADS, SEEDS, SPLITS, load_index, metadata, save_arrays
from crisphash.report import save_results, summarize


class ProtocolTests(unittest.TestCase):
    def test_kernel_and_binary_maps(self):
        codes = np.random.default_rng(0).integers(0, 2, size=(6, BITS), dtype=np.uint8)
        matches = codes[:, None, :] == codes[None, :, :]
        expected = matches.mean(axis=2)
        with tempfile.TemporaryDirectory(dir=".") as folder:
            actual = hamming_kernel(codes, codes, block_size=2, path=Path(folder) / "kernel")
            np.testing.assert_array_equal(actual, expected)
            del actual
        mapped = feature_map(codes)
        np.testing.assert_allclose(mapped @ mapped.T + 0.5, expected, rtol=0, atol=1e-14)
        content = content_map(codes)
        weighted = (matches.sum(2) + matches[:, :, 504:756].sum(2)) / (BITS + 252)
        np.testing.assert_allclose(content @ content.T + 0.5, weighted, rtol=0, atol=1e-14)

    def test_ranking_and_sample_sd(self):
        trials = [dict(C=penalty, validation=dict(accuracy=0.8, f1=fscore, auc=auc))
                  for penalty, fscore, auc in [(0.1, 0.5, 1.0), (1, 0.7, 0.8), (10, 0.7, 0.8)]]
        self.assertEqual(max(trials, key=rank)["C"], 1)
        rows = [dict(dataset="test", classifier="LR", seed=seed, accuracy=seed / 4,
                     f1=0, auc=0, precision=0, recall=0) for seed in SEEDS]
        self.assertEqual(summarize(rows)["accuracy"], "50.00 ± 39.53")
        for row, hits in zip(rows, [118, 124, 121, 126, 128]):
            row["accuracy"] = hits / 152
        self.assertEqual(summarize(rows)["accuracy"], "81.18 ± 2.62")
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

    def test_consistency_of_frozen_indices(self):
        for dataset in DATASETS:
            index = load_index(dataset)
            self.assertEqual(len(index["ids"]), len(np.unique(index["ids"])))
            counts = {split: int((index["splits"] == split).sum()) for split in SPLITS}
            self.assertEqual(counts, metadata(dataset)["counts"])
            self.assertEqual(sum(counts.values()), len(index["labels"]))

    def test_reject_modified_codes(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            ids = load_index("BACE")["ids"]
            zeros = np.zeros((len(ids), BITS // 8), dtype=np.uint8)
            save_arrays(Path(folder) / "BACE/seed0.npz", ids=ids, codes=zeros)
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_codes(Path(folder), "BACE", 0, ids)

    def test_reports_use_only_current_runs(self):
        rows = [dict(dataset="example", classifier=head, seed=seed, C=1, accuracy=value,
                     f1=0, auc=0, precision=0, recall=0)
                for seed in SEEDS for head, value in zip(HEADS, (0.25, 0.75))]
        with tempfile.TemporaryDirectory(dir=".") as directory:
            folder = Path(directory)
            save_results(folder, rows)
            with (folder / "summary.csv").open(encoding="utf-8", newline="") as stream:
                summary = {row["classifier"]: row["accuracy"] for row in csv.DictReader(stream)}
            self.assertEqual(summary, {"LR": "25.00 ± 0.00", "SVM": "75.00 ± 0.00"})
            save_results(folder, rows[:1])
            self.assertFalse((folder / "summary.csv").exists())
            with (folder / "per_seed.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)
