"""Oriented incidence, unsigned cross-order transport and local Hodge operators."""

import numpy as np
import torch
from scipy import sparse


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def normalize_rows(matrix):
    norms = np.asarray(abs(matrix).sum(axis=1)).ravel()
    return sparse.diags(1 / np.maximum(norms, 1e-12)) @ matrix


def as_tensor(matrix, device):
    matrix = matrix.tocsr()
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, device=device),
        torch.as_tensor(matrix.indices, device=device),
        torch.as_tensor(matrix.data, device=device, dtype=torch.float64),
        size=matrix.shape, device=device,
    )


def boundaries(node_count, edges):
    """Orient a simple graph by node index and fill each distinct 3-clique once."""
    edges = np.asarray(edges)
    if edges.size and (edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer)):
        raise ValueError("Expected an integer edge array with shape (E, 2)")
    if edges.size and (edges.min() < 0 or edges.max() >= node_count):
        raise ValueError("Edge endpoint outside the node array")
    pairs = sorted({tuple(sorted(edge)) for edge in edges.reshape(-1, 2).tolist() if edge[0] != edge[1]})
    edge_ids = {pair: index for index, pair in enumerate(pairs)}
    neighbors = [set() for _ in range(node_count)]
    for left, right in pairs:
        neighbors[left].add(right)
        neighbors[right].add(left)
    faces = [(edge_ids[left, right], edge_ids[left, third], edge_ids[right, third])
             for left, right in pairs for third in sorted(neighbors[left] & neighbors[right])
             if third > right]
    endpoints = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    vertices = sparse.csr_matrix(
        (np.tile([-1.0, 1.0], len(pairs)), (endpoints.ravel(), np.repeat(np.arange(len(pairs)), 2))),
        shape=(node_count, len(pairs)),
    )
    triangles = sparse.csr_matrix(
        (np.tile([1.0, -1.0, 1.0], len(faces)),
         (np.asarray(faces, dtype=np.int64).ravel(), np.repeat(np.arange(len(faces)), 3))),
        shape=(len(pairs), len(faces)),
    )
    return endpoints, vertices, triangles


class Complex:
    def __init__(self, node_count, edges, device):
        endpoints, vertices, triangles = boundaries(node_count, edges)
        self.left, self.right = endpoints.T
        laplacians = (vertices @ vertices.T, vertices.T @ vertices + triangles @ triangles.T,
                      triangles.T @ triangles)
        self.local = [as_tensor(normalize_rows(matrix.multiply(matrix)), device) for matrix in laplacians]
        self.to_nodes = normalize_rows(abs(vertices))
        self.to_faces = normalize_rows(abs(triangles).T)
        self.down = (as_tensor(self.to_nodes, device), as_tensor(normalize_rows(abs(triangles)), device))
        self.up = (as_tensor(normalize_rows(abs(vertices).T), device), as_tensor(self.to_faces, device))

    def lift(self, features):
        first, second = features[self.left], features[self.right]
        channels = (first + second, np.abs(first - second), first * second)
        edges = np.concatenate([unit(channel) for channel in channels], axis=1)
        return features, edges, self.to_faces @ edges

    def relations(self, modalities, boxes, device):
        """Edge agreement, pairwise disagreement and modality-specific node routing."""
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        distances = np.abs(centers[self.left] - centers[self.right]).sum(1)
        geometry = np.exp(-distances / 0.15)
        similarities, routes = [], []
        for name, features in modalities.items():
            cosine = (features[self.left] * features[self.right]).sum(1)
            similarities.append(geometry if name == "bbox" else cosine)
            affinity = geometry if name == "bbox" else np.clip((cosine + 1) / 2, 0, 1)
            weight = 0.1 + 0.9 * affinity
            adjacency = sparse.coo_matrix(
                (np.r_[weight, weight], (np.r_[self.left, self.right], np.r_[self.right, self.left])),
                shape=(len(boxes), len(boxes)),
            ).tocsr()
            routes.append(as_tensor(normalize_rows(adjacency + sparse.eye(len(boxes))), device))
        spatial, content, visual = similarities
        relation = np.column_stack([spatial, content, visual, np.abs(spatial - content),
                                    np.abs(spatial - visual), np.abs(content - visual)])
        return (self.to_nodes @ relation, relation, self.to_faces @ relation), routes
