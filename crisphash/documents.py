"""Build document graphs from D4LA OCR words or DocLayNet digital cells."""

import hashlib
import json
import math
import pickle
from io import BytesIO
from pathlib import Path

import numpy as np

from .encoder import Graph
from .protocol import metadata
from .visual import extract


class OCRReader(pickle.Unpickler):
    """Only the array types used by the fingerprinted D4LA OCR files."""

    def find_class(self, module, name):
        if (module, name) not in {("numpy.core.multiarray", "_reconstruct"),
                                  ("numpy", "ndarray"), ("numpy", "dtype")}:
            raise ValueError(f"Unexpected OCR object: {module}.{name}")
        return super().find_class(module, name)


def text_hash(text):
    vector = np.zeros(128, dtype=np.float32)
    text = " ".join(str(text).lower().split())
    for width in (1, 2, 3):
        for start in range(len(text) - width + 1):
            gram = text[start:start + width].encode()
            digest = hashlib.blake2b(gram, digest_size=8).digest()
            vector[int.from_bytes(digest[:4], "little") % 128] += 1 if digest[4] & 1 else -1
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def box_distance(first, second):
    horizontal = max(0, first[0] - second[2], second[0] - first[2])
    vertical = max(0, first[1] - second[3], second[1] - first[3])
    return math.isqrt(horizontal ** 2 + vertical ** 2)


def spatial_edges(boxes, neighbors=10):
    """Doc2Graph's expanding rectangle rule, preserving projection order for ties."""
    edges = set()
    left, top, right, bottom = np.asarray(boxes).T
    for index, box in enumerate(boxes):
        width, height = box[2] - box[0], box[3] - box[1]
        for scale in range(2, 100):
            horizontal, vertical = width * scale, height * scale
            if width > height:
                horizontal //= 4
            else:
                vertical //= 4
            start = max(0, box[0] - horizontal)
            across = (right > start) & (left < box[2] + horizontal)
            down = (bottom > box[1] - vertical) & (top < box[3] + vertical)
            if np.count_nonzero(across & down) >= neighbors:
                break
        projected = np.flatnonzero(across)
        order = np.argsort(np.maximum(left[projected], start), kind="stable")
        seen = set(projected[order].tolist())
        candidates = list(set(other for other in seen if down[other]))
        candidates.remove(index)
        distances = [box_distance(box, boxes[other]) for other in candidates]
        for position in np.argsort(distances)[:neighbors]:
            other = candidates[position]
            edges.add((min(index, other), max(index, other)))
    return np.asarray(sorted(edges), dtype=np.int32).reshape(-1, 2)


def page_graph(cells, width, height):
    boxes, content = [], []
    for text, (left, top, span, depth) in cells:
        coords = np.asarray([left, top, left + span, top + depth], dtype=float)
        if span <= 0 or depth <= 0 or not np.isfinite(coords).all():
            continue
        coords = np.clip(coords, 0, [width, height, width, height]).astype(np.int64)
        if coords[2] <= coords[0] or coords[3] <= coords[1]:
            continue
        boxes.append(coords.tolist())
        content.append(text_hash(text))
    if not boxes:
        return (np.zeros((1, 128), np.float32), np.array([[0, 0, 1, 1]], np.float32),
                np.empty((0, 2), np.int32))
    edges = spatial_edges(boxes)
    normalized = np.asarray(boxes, np.float32) / np.array([width, height, width, height], np.float32)
    return np.stack(content), normalized, edges


class Documents:
    def __init__(self, dataset, index, root):
        self.index = index
        self.dataset = dataset
        self.classes = metadata(dataset)["classes"]
        self.folder = root / dataset
        if dataset == "D4LA" and not self.folder.exists():
            self.folder = root / "D4LA_source" / "D4LA"

    def d4la(self, position):
        name = self.index["file_name"][position]
        path = self.folder / "VGT_D4LA_grid_pkl" / Path(name).with_suffix(".pkl")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.index["ocr_sha256"][position]:
            raise ValueError(f"D4LA OCR checksum mismatch: {path}")
        data = OCRReader(BytesIO(raw)).load()
        cells = zip(data["texts"], data["bbox_texts_list"], strict=True)
        image = self.folder / (self.index["original_split"][position] + "_images") / name
        return image, cells, int(self.index["width"][position]), int(self.index["height"][position])

    def doclaynet(self, position):
        page_id = self.index["page_hash"][position]
        path = self.folder / "JSON" / f"{page_id}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        header = data["metadata"]
        if header["page_hash"] != page_id or header["doc_category"] != self.classes[self.index["labels"][position]]:
            raise ValueError(f"DocLayNet metadata mismatch: {path}")
        image = self.folder / "PNG" / f"{page_id}.png"
        cells = ((cell["text"], cell["bbox"]) for cell in data["cells"])
        return image, cells, int(header["coco_width"]), int(header["coco_height"])

    def __getitem__(self, position):
        reader = self.d4la if self.dataset == "D4LA" else self.doclaynet
        image, cells, width, height = reader(position)
        text, boxes, edges = page_graph(cells, width, height)
        local, page = extract(image, boxes)
        return Graph(text, boxes, edges, local, page)
