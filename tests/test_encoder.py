import hashlib
import unittest

import numpy as np
import torch

from crisphash.documents import page_graph
from crisphash.encoder import CrispHash, Graph
from crisphash.molecules import simplicial_edges
from crisphash.topology import boundaries


def fixture(count):
    stream = np.random.default_rng(32)
    corner = stream.uniform(0, 0.7, (count, 2))
    edges = [] if count == 1 else [[0, 1], [0, 2], [1, 2], [1, 3], [3, 4]]
    return Graph(stream.normal(size=(count, 128)), np.c_[corner, corner + 0.2],
                 np.asarray(edges, dtype=int).reshape(-1, 2), stream.normal(size=(count, 128)),
                 stream.normal(size=128))


class EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_original_bitstreams(self):
        expected = {
            (1, 0): "ba2fc4957e1c3187b293b1a35b70d2a892abaaa28edce1af89b42c2f701414dc",
            (1, 4): "c3e02c678c509dd4cc184f7354f0028b212a173106c18f5f6c9e82a95bcfa7fc",
            (5, 0): "d719bcee7fe877b9b5b50b11436c044eb2dfc1964d57008b5ae0b8071d14f95d",
            (5, 4): "8a8359d99e5ad68666b764caa976cd7330813c832ebc865c8fffa28364db2f7a",
        }
        for seed in (0, 4):
            encoder = CrispHash(seed)
            for count in (1, 5, 1):
                code = encoder.encode(fixture(count))
                self.assertEqual(code.shape, (4096,))
                self.assertEqual(hashlib.sha256(code).hexdigest(), expected[count, seed])

    def test_oriented_boundaries(self):
        endpoints, vertices, triangles = boundaries(4, [[1, 0], [0, 1], [0, 2], [2, 1], [3, 3]])
        self.assertEqual(len(endpoints), 3)
        self.assertEqual(triangles.shape, (3, 1))
        self.assertEqual((vertices @ triangles).nnz, 0)
        with self.assertRaises(ValueError):
            boundaries(2, [[0, 2]])

    def test_wedge_policy(self):
        chain = [{1: ()}, {0: (), 2: ()}, {1: ()}]
        np.testing.assert_array_equal(simplicial_edges(chain), [[0, 1], [0, 2], [1, 2]])
        triangle = [{1: (), 2: ()}, {0: (), 2: ()}, {0: (), 1: (), 3: ()}, {2: ()}]
        np.testing.assert_array_equal(simplicial_edges(triangle), [[0, 1], [0, 2], [1, 2], [2, 3]])

    def test_document_boxes(self):
        cells = [("dummy", [5, 4, 0, 2]), ("one", [-2, 1, 8, 3]), ("two", [6, 5, 10, 9])]
        text, boxes, edges = page_graph(cells, 10, 10)
        self.assertEqual(text.shape, (2, 128))
        np.testing.assert_allclose(boxes, [[0, 0.1, 0.6, 0.4], [0.6, 0.5, 1, 1]])
        np.testing.assert_array_equal(edges, [[0, 1]])
        text, boxes, edges = page_graph([], 10, 10)
        self.assertFalse(text.any())
        np.testing.assert_array_equal(boxes, [[0, 0, 1, 1]])
        self.assertEqual(edges.shape, (0, 2))
