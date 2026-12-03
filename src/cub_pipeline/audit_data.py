"""Read-only exact and perceptual cross-split image audit."""

import argparse
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import load_config
from .data import build_split, dataset_fingerprint, split_fingerprint
from .experiment import write_json

POSITIONS = np.arange(32) + 0.5
DCT = np.cos(np.pi / 32 * np.outer(np.arange(8), POSITIONS))


def pack(bits):
    return np.packbits(bits.ravel()).view(np.uint64)[0]


def fingerprints(path):
    with path.open("rb") as image:
        exact = hashlib.file_digest(image, "sha256").hexdigest()
    with Image.open(path) as image:
        gray = (
            ImageOps.exif_transpose(image)
            .convert("L")
            .resize((32, 32), Image.Resampling.LANCZOS)
        )
    pixels = np.asarray(gray, dtype=np.float32)

    def perceptual(values):
        coefficients = DCT @ values @ DCT.T
        return pack(coefficients > np.median(coefficients.ravel()[1:]))

    return exact, perceptual(pixels), perceptual(pixels[:, ::-1])


def audit(config, output, threshold=6):
    training, internal, manifest = build_split(config)
    all_samples = training + internal
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = list(pool.map(fingerprints, (path for path, _ in all_samples)))
    records = manifest["train"] + manifest["internal_val"]
    groups = defaultdict(list)
    for index, (digest, _, _) in enumerate(hashes):
        groups[digest].append(index)
    boundary = len(training)
    exact = [
        {
            "sha256": digest,
            "train": [records[i] for i in indices if i < boundary],
            "internal_val": [records[i] for i in indices if i >= boundary],
        }
        for digest, indices in groups.items()
        if len(indices) > 1
    ]
    train_hashes = np.asarray([row[1] for row in hashes[:boundary]], dtype=np.uint64)
    suspected = []
    for i, (digest, normal, flipped) in enumerate(hashes[boundary:], start=boundary):
        distances = np.minimum(
            np.bitwise_count(train_hashes ^ normal),
            np.bitwise_count(train_hashes ^ flipped),
        )
        for j in np.flatnonzero(distances <= threshold):
            if digest != hashes[j][0]:
                suspected.append(
                    {
                        "distance": int(distances[j]),
                        "train": records[j],
                        "internal_val": records[i],
                    }
                )
    suspected.sort(key=lambda row: row["distance"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "split_manifest.json", manifest)
    write_json(
        output / "integrity.json",
        {
            "split_sha256": split_fingerprint(manifest),
            "train_count": boundary,
            "internal_val_count": len(internal),
            "phash_max_hamming_distance": threshold,
            "exact_duplicate_groups": exact,
            "suspected_cross_split_pairs": suspected,
            "dataset_sha256": None
            if any(group["train"] and group["internal_val"] for group in exact)
            else dataset_fingerprint(training, internal),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(load_config(args.config), args.output)


if __name__ == "__main__":
    main()
