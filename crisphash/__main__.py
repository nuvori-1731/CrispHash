"""Encode multimodal graphs and evaluate CrispHash with LR or SVM."""

import argparse
import os
from pathlib import Path

blas_threads = int(os.environ.get("CRISPHASH_BLAS_THREADS", "1"))
if blas_threads < 1:
    raise ValueError("CRISPHASH_BLAS_THREADS must be positive")
os.environ["OPENBLAS_NUM_THREADS"] = str(blas_threads)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from .evaluation import evaluate, load_codes
from .protocol import DATASETS, HEADS, REFERENCE, SEEDS, SPLIT_DIR, load_index
from .report import save_results, verify


def arguments():
    parser = argparse.ArgumentParser(prog="python -m crisphash", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("run", "Encode raw inputs, fit classifiers and report test metrics"),
        ("check", "Encode a few raw examples from each split and check their bits"),
        ("encode", "Generate packed binary codes from raw inputs"),
        ("fit", "Fit classifiers from existing packed codes"),
        ("verify", "Re-score archived predictions or a local run without fitting"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
        command.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
        if name not in ("encode", "check"):
            command.add_argument("--heads", nargs="+", choices=HEADS, default=HEADS)
        if name == "verify":
            command.add_argument("--results", type=Path, default=REFERENCE,
                                 help="Directory with predictions and runs (default: archived predictions)")
            command.add_argument("--exact-predictions", action="store_true",
                                 help="Also require identical per-sample predictions and probabilities")
        else:
            command.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
        if name in ("encode", "run", "fit"):
            command.add_argument("--output", type=Path, default=Path("results"))
            command.add_argument("--allow-code-drift", action="store_true",
                                 help="Continue after a checksum mismatch; verification still reports drift")
        if name in ("encode", "run", "check"):
            command.add_argument("--data", type=Path, default=Path("data"))
        if name in ("encode", "run"):
            command.add_argument("--workers", type=int, default=1, help="CPU encoding processes")
            command.add_argument("--resume", action="store_true", help="Reuse completed encoding chunks")
        if name in ("run", "fit"):
            command.add_argument("--kernel-dir", type=Path, help="Use disk-backed uniform Hamming kernels")
        if name == "fit":
            command.add_argument("--codes", type=Path, required=True, help="Directory of packed codes")
    args = parser.parse_args()
    for field in ("datasets", "seeds", "heads"):
        values = getattr(args, field, ())
        if len(values) != len(set(values)):
            parser.error(f"Duplicate --{field}")
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    if hasattr(args, "output") and any(args.output.resolve().is_relative_to(path)
                                       for path in (REFERENCE, SPLIT_DIR)):
        parser.error("Choose an output directory outside the frozen reference data")
    return args


def resolve_device(requested, dataset):
    import torch

    if requested == "auto":
        return "cuda" if dataset in ("D4LA", "DocLayNet") and torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA are supported")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; use --device cpu")
    return str(device)


def main():
    args = arguments()
    if args.command == "verify":
        verify(args.results, args.datasets, args.heads, args.seeds, exact=args.exact_predictions)
        return

    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for dataset in args.datasets:
        device = resolve_device(args.device, dataset)
        index = load_index(dataset)
        print(f"{dataset}: {len(index['ids'])} samples, device={device}", flush=True)
        if args.command == "check":
            from .pipeline import check_inputs

            check_inputs(dataset, index, args.seeds, device, args.data)
            continue
        code_dir = args.codes if args.command == "fit" else args.output / "codes"
        if args.command != "fit":
            from .pipeline import encode_dataset

            encode_dataset(dataset, index, args.seeds, device, args.data, code_dir,
                           args.workers, args.resume, args.allow_code_drift)
        if args.command == "encode":
            continue
        for seed in args.seeds:
            codes = load_codes(code_dir, dataset, seed, index["ids"], args.allow_code_drift)
            for head in args.heads:
                print(f"Fitting {dataset} {head} seed={seed}", flush=True)
                rows.append(evaluate(codes, index, dataset, seed, head, device, args.output, args.kernel_dir))
            del codes
    if rows:
        save_results(args.output, rows)


if __name__ == "__main__":
    main()
