"""CrispHash graph encoder. Random streams are keyed, not consumed across graphs."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from .protocol import ROUNDS, WIDTH
from .topology import Complex, unit


@dataclass(frozen=True)
class Graph:
    text: np.ndarray
    bbox: np.ndarray
    edges: np.ndarray
    local: np.ndarray
    page: np.ndarray

    def __post_init__(self):
        count = len(self.text)
        if (not count or self.text.ndim != 2 or self.text.shape[1] == 0
                or self.bbox.shape != (count, 4) or self.local.shape != (count, 128)
                or self.page.shape != (128,)):
            raise ValueError("Expected aligned content, xyxy boxes, local128 and page128 features")
        if not all(np.isfinite(array).all() for array in (self.text, self.bbox, self.local, self.page)):
            raise ValueError("Non-finite graph features")
        if self.bbox.min() < 0 or self.bbox.max() > 1:
            raise ValueError("Expected normalized boxes")


def generator(key):
    digest = hashlib.sha256(repr(key).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def spatial_descriptor(text, boxes, grid):
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    cells = np.minimum((centers * grid).astype(int), grid - 1)
    ids = cells[:, 1] * grid + cells[:, 0]
    sums = np.zeros((grid * grid, text.shape[1]))
    np.add.at(sums, ids, text)
    counts = np.bincount(ids, minlength=grid * grid)
    pooled = unit(sums) * np.sqrt(counts[:, None] / len(text))
    return np.r_[pooled.ravel(), np.sqrt(counts / len(text))].astype(np.float32)


class CrispHash:
    """Hash a graph into 4096 bits without fitting parameters or accessing labels."""

    def __init__(self, seed=0, device="cpu", width=WIDTH, rounds=ROUNDS):
        if width < 1 or rounds < 0:
            raise ValueError("Invalid propagation width or round count")
        self.seed = int(seed)
        self.device = device
        self.width = width
        self.rounds = rounds
        self.weights = {}

    def project(self, features, key, bits):
        values = torch.as_tensor(features, device=self.device, dtype=torch.float64)
        if key not in self.weights:
            weights = generator(key).standard_normal((values.shape[-1], bits))
            self.weights[key] = torch.as_tensor(weights, device=self.device, dtype=torch.float64)
        return values @ self.weights[key] > 0

    def signed_hash(self, features, key):
        stream = (self.seed, key, features.shape[-1])
        return self.project(features, stream, self.width).to(torch.float64) * 2 - 1

    def propagate(self, initial, branch, topology, routes):
        states = initial
        traces = []
        for step in range(self.rounds + 1):
            for state in states:
                pooled = state.mean(0) if len(state) else state.new_zeros(self.width)
                traces.append(pooled)
            if step == self.rounds:
                break
            nodes, edges, faces = states
            lower = (torch.zeros_like(nodes), topology.up[0] @ nodes, topology.up[1] @ edges)
            higher = (topology.down[0] @ edges, topology.down[1] @ faces, torch.zeros_like(faces))
            updated = []
            for order, state in enumerate(states):
                operator = topology.local[order]
                once = operator @ state
                parts = [initial[order], state, once, operator @ once, lower[order], higher[order]]
                if order == 0:
                    parts.extend(route @ state for route in routes)
                updated.append(self.signed_hash(torch.cat(parts, dim=1), ("round", branch, order, step)))
            states = updated
        return traces

    def structural_bits(self, modalities, boxes, edges):
        topology = Complex(len(boxes), edges, self.device)
        relation, routes = topology.relations(modalities, boxes, self.device)
        traces = []
        for name, features in modalities.items():
            initial = [self.signed_hash(values, ("initial", name, order))
                       for order, values in enumerate(topology.lift(features))]
            traces.extend(self.propagate(initial, ("modality", name), topology, routes))
        branch = ("relation", tuple(modalities))
        initial = [self.signed_hash(values, (*branch, order)) for order, values in enumerate(relation)]
        traces.extend(self.propagate(initial, branch, topology, routes))
        occupancy = (torch.cat(traces).cpu().numpy() + 1) / 2
        stream = generator((self.seed, ("occupancy", len(occupancy), 252)))
        return occupancy[stream.integers(len(occupancy), size=252)] > stream.random(252)

    def readout(self, modalities, text, boxes, page, edge_count):
        statistics = {name: np.r_[values.mean(0), values.std(0)] for name, values in modalities.items()}
        parts = []
        for key, values in ((("node", "bbox"), statistics["bbox"]),
                            (("node", "text"), statistics["text"]), (("graph", "page"), page)):
            stream = (self.seed, (key, len(values), 252))
            parts.append(self.project(values, stream, 252).cpu().numpy())
        counts = np.array([len(text), edge_count])
        stream = generator((self.seed, ("counts", 2)))
        parts.append(np.log1p(counts[stream.integers(2, size=16)]) > stream.uniform(0, np.log1p(10000), 16))
        for grid in (2, 4):
            descriptor = spatial_descriptor(text, boxes, grid)
            stream = ("layout_v3", self.seed, f"spatial{grid}", len(descriptor))
            parts.append(self.project(descriptor, stream, 1024).cpu().numpy())
        visual_key = ("layout_v3", self.seed, "visual", len(page))
        local = statistics["visual"]
        local_key = (self.seed, ("trimodal", ("local_visual", len(local), 1024)))
        parts.append(self.project(page.astype(np.float32), visual_key, 1024)[:512].cpu().numpy())
        parts.append(self.project(local, local_key, 1024)[:512].cpu().numpy())
        return parts

    @torch.inference_mode()
    def encode(self, graph):
        text = np.asarray(graph.text, dtype=np.float64)
        boxes = np.asarray(graph.bbox, dtype=np.float64)
        page = unit(np.asarray(graph.page, dtype=np.float64))
        modalities = dict(bbox=unit(boxes), text=unit(text), visual=unit(graph.local.astype(np.float64)))
        structure = self.structural_bits(modalities, boxes, graph.edges)
        blocks = self.readout(modalities, text, boxes, page, len(graph.edges))
        return np.concatenate([structure, *blocks]).astype(np.uint8)
