"""Molecular input adapters for the pinned SGGRL CSV, text and geometry arrays."""

import csv
import hashlib
from io import BytesIO
from itertools import combinations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from .encoder import Graph
from .protocol import metadata
from .topology import unit
from .visual import extract


ATOM_KEYS = ("atomic_num", "formal_charge", "degree", "chiral_tag", "total_numHs",
             "is_aromatic", "hybridization")
BOND_KEYS = ("bond_type", "bond_dir", "is_in_ring")


def digest(value):
    return hashlib.sha256(repr(value).encode()).digest()


def sketch(items):
    vector = np.zeros(128)
    for key, value in items:
        hashed = digest(key)
        index = int.from_bytes(hashed[:8], "little") % len(vector)
        vector[index] += value if hashed[8] & 1 else -value
    return vector


def chemical_neighbors(geometry):
    neighbors = [{} for _ in geometry["atomic_num"]]
    for number, (left, right) in enumerate(geometry["edges"]):
        if left == right:
            continue
        attributes = tuple(int(geometry[key][number]) for key in BOND_KEYS)
        bond = (attributes, float(geometry["bond_length"][number]))
        neighbors[left][right] = neighbors[right][left] = bond
    return neighbors


def simplicial_edges(neighbors):
    """Close original wedges only for molecules without a native triangle."""
    edges = {(left, right) for left, adjacent in enumerate(neighbors) for right in adjacent if left < right}
    if not any(neighbors[left].keys() & neighbors[right].keys() for left, right in edges):
        for adjacent in neighbors:
            edges.update(combinations(sorted(adjacent), 2))
    return np.asarray(sorted(edges), dtype=np.int32).reshape(-1, 2)


def atom_features(geometry, neighbors):
    categories = [tuple(int(geometry[key][index]) for key in ATOM_KEYS) for index in range(len(neighbors))]
    environments = [[digest(("atom", category)).hex() for category in categories]]
    for _ in range(2):
        previous = environments[-1]
        updated = []
        for index, adjacent in enumerate(neighbors):
            context = sorted((attributes, previous[other]) for other, (attributes, _) in adjacent.items())
            updated.append(digest((previous[index], tuple(context))).hex())
        environments.append(updated)
    centers = np.linspace(0.8, 2.4, 12)
    result = []
    for index, adjacent in enumerate(neighbors):
        items = [(("category", pair), 1.0) for pair in zip(ATOM_KEYS, categories[index])]
        items.extend((("environment", radius, environments[radius][index]), 1.0) for radius in (1, 2))
        for other, (attributes, length) in adjacent.items():
            items.append((("neighbor", attributes, categories[other]), 1 / np.sqrt(len(adjacent))))
            radial = np.exp(-0.5 * ((length - centers) / 0.12) ** 2)
            items.extend((("length_rbf", position), float(value) / len(adjacent))
                         for position, value in enumerate(radial))
        result.append(sketch(items))
    return unit(np.asarray(result))


def content(geometry, neighbors, tokens=None):
    local = atom_features(geometry, neighbors)
    if tokens is None:
        return local
    sequence = sketch(((width, tuple(tokens[start:start + width])), 1.0)
                      for width in (1, 2, 3) for start in range(len(tokens) - width + 1))
    return unit(np.c_[local, np.tile(unit(unit(sequence)), (len(local), 1))])


def draw(smiles, atomic_numbers, neighbors):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid SMILES")
    np.testing.assert_array_equal([atom.GetAtomicNum() for atom in molecule.GetAtoms()], atomic_numbers)
    bonds = {tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))) for bond in molecule.GetBonds()}
    expected = {(left, right) for left, adjacent in enumerate(neighbors) for right in adjacent if left < right}
    if bonds != expected:
        raise ValueError("SMILES and geometry have different connectivity")
    rdDepictor.Compute2DCoords(molecule, canonOrient=True, clearConfs=True)
    drawer = rdMolDraw2D.MolDraw2DCairo(512, 512)
    drawer.drawOptions().padding = 0.10
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, molecule)
    coordinates = [drawer.GetDrawCoords(index) for index in range(len(neighbors))]
    centers = np.asarray([(point.x, point.y) for point in coordinates])
    drawer.FinishDrawing()
    distances = [np.linalg.norm(centers[left] - centers[right]) for left, right in bonds]
    half = float(np.clip(np.median(distances) if distances else 32.0, 12.0, 96.0))
    boxes = np.clip(np.c_[centers - half, centers + half] / 512, 0, 1).astype(np.float32)
    return BytesIO(drawer.GetDrawingText()), boxes


class Molecules:
    def __init__(self, dataset, index, root):
        self.dataset = dataset
        self.ids = index["ids"]
        folder = root / "SGGRL" / "data"
        if not folder.exists():
            folder = root / "SGGRL" / "sggrl_data"
        for filename, expected in metadata(dataset)["input_sha256"].items():
            path = folder / filename
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected SGGRL input: {path}")
        name = dataset.lower()
        with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        label_key = "Class" if dataset == "BACE" else "p_np"
        labels = [int(float(self.rows[number][label_key])) for number in self.ids]
        np.testing.assert_array_equal(labels, index["labels"])
        lines = (folder / f"{name}.txt").read_text(encoding="utf-8").splitlines()
        self.tokens = [line.split() for line in lines if line.strip()]
        self.arrays = {}
        with np.load(folder / name / "part-000000.npz", allow_pickle=False) as archive:
            for key in (*ATOM_KEYS, *BOND_KEYS, "bond_length", "edges"):
                lengths = archive[key + ".seq_len"]
                self.arrays[key] = np.split(archive[key], np.cumsum(lengths)[:-1])

    def __getitem__(self, position):
        number = self.ids[position]
        geometry = {key: values[number] for key, values in self.arrays.items()}
        neighbors = chemical_neighbors(geometry)
        tokens = self.tokens[number] if self.dataset == "BBBP" else None
        text = content(geometry, neighbors, tokens)
        image, boxes = draw(self.rows[number]["smiles"].strip(), geometry["atomic_num"], neighbors)
        local, page = extract(image, boxes)
        return Graph(text, boxes, simplicial_edges(neighbors), local, page)
