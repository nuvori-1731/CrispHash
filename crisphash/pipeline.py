"""Bounded-memory encoding, with restartable chunks for long document runs."""

import hashlib
import multiprocessing
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .encoder import CrispHash
from .evaluation import load_codes
from .protocol import BITS, metadata, save_arrays


CHUNK_SIZE = 64


def open_dataset(dataset, index, root):
    if dataset in ("BACE", "BBBP"):
        from .molecules import Molecules

        return Molecules(dataset, index, root)
    from .documents import Documents

    return Documents(dataset, index, root)


def check_inputs(dataset, index, seeds, device, root):
    info = metadata(dataset)
    source = open_dataset(dataset, index, root)
    graphs = [source[position] for position in info["probe_positions"]]
    for seed in seeds:
        encoder = CrispHash(seed=seed, device=device)
        codes = np.stack([encoder.encode(graph) for graph in graphs])
        if hashlib.sha256(codes).hexdigest() != info["probe_sha256"][str(seed)]:
            raise ValueError(f"{dataset} seed={seed}: raw-input probe differs from the reference")
    print(f"{dataset}: {len(graphs)} raw graphs × {len(seeds)} seeds match bit for bit", flush=True)


def initialize(dataset, index, root, seeds, device):
    global samples, encoders
    torch.set_num_threads(1)
    samples = open_dataset(dataset, index, root)
    encoders = [CrispHash(seed=seed, device=device) for seed in seeds]


def encode_chunk(bounds):
    start, stop = bounds
    chunk = np.empty((len(encoders), stop - start, BITS // 8), dtype=np.uint8)
    for position in range(start, stop):
        graph = samples[position]
        for row, encoder in enumerate(encoders):
            try:
                code = encoder.encode(graph)
            except torch.cuda.OutOfMemoryError:
                warnings.warn(f"CUDA out of memory at position {position}; encoding this graph on CPU")
                torch.cuda.empty_cache()
                code = CrispHash(seed=encoder.seed, device="cpu").encode(graph)
            chunk[row, position - start] = np.packbits(code)
    return bounds, chunk


def process_chunks(pending, workers, arguments):
    if not pending:
        return
    if workers == 1:
        initialize(*arguments)
        yield from map(encode_chunk, pending)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize, initargs=arguments) as pool:
            yield from pool.map(encode_chunk, pending)


def encode_dataset(dataset, index, seeds, device, root, code_dir, workers, resume, allow_drift):
    ids = index["ids"]
    folder = code_dir / dataset
    if resume and all((folder / f"seed{seed}.npz").exists() for seed in seeds):
        for seed in seeds:
            load_codes(code_dir, dataset, seed, ids)
        print(f"{dataset}: reused verified codes", flush=True)
        return
    if device != "cpu" and workers > 1:
        print("Using one encoder process on CUDA", flush=True)
        workers = 1
    info = metadata(dataset)
    fingerprint = hashlib.sha256(repr((str(root.resolve()), info["split_sha256"], tuple(seeds), device)).encode())
    for source in sorted(Path(__file__).parent.glob("*.py")):
        fingerprint.update(source.read_bytes())
    progress = folder / (".chunks-" + fingerprint.hexdigest()[:16])
    packed = np.empty((len(seeds), len(ids), BITS // 8), dtype=np.uint8)
    pending = []
    for start in range(0, len(ids), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(ids))
        path = progress / f"{start}.npz"
        if resume and path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["ids"], ids[start:stop])
                packed[:, start:stop] = saved["codes"]
        else:
            pending.append((start, stop))
    arguments = dataset, index, root, seeds, device
    for (start, stop), chunk in process_chunks(pending, workers, arguments):
        packed[:, start:stop] = chunk
        save_arrays(progress / f"{start}.npz", ids=ids[start:stop], codes=chunk)
        if start % 512 == 0 or stop == len(ids):
            print(f"{dataset}: encoded through {stop}/{len(ids)}", flush=True)
    for seed, bits in zip(seeds, packed):
        digest = hashlib.sha256(np.unpackbits(bits, axis=1)).hexdigest()
        if digest != info["code_sha256"][str(seed)]:
            message = f"{dataset} seed={seed}: unexpected code digest {digest}"
            if not allow_drift:
                raise ValueError(message + "; check inputs and versions or use --allow-code-drift to investigate")
            warnings.warn(message)
        else:
            print(f"{dataset} seed={seed}: exact code match", flush=True)
        save_arrays(folder / f"seed{seed}.npz", ids=ids, codes=bits)
    for start in range(0, len(ids), CHUNK_SIZE):
        (progress / f"{start}.npz").unlink()
    progress.rmdir()
