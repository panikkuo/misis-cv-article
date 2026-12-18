from pathlib import Path
from collections import defaultdict, Counter
import csv
import random
import shutil

import torch
from safetensors.torch import load_file, save_file
from tqdm import tqdm


SOURCE_DIR = Path("data/latents_sd_vae_ft_mse_256")

SHARD_SIZE = 1024
SEED = 42

FIELDS = [
    "index",
    "source_path",
    "label_id",
    "label_name",
    "shard",
    "offset",
]

TENSOR_KEYS = ["mean", "logvar", "labels"]


def split_manifest(records):
    rng = random.Random(SEED)
    groups = defaultdict(list)

    for row in records:
        groups[row["label_id"]].append(row)

    d25 = []
    d50 = []

    for label in sorted(groups):
        group = groups[label]
        rng.shuffle(group)

        n = len(group)

        d25.extend(group[:n // 4])
        d50.extend(group[:n // 2])

    return d25, d50


def build_dataset(records, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)

    shutil.copy2(
        SOURCE_DIR / "metadata.json",
        output_dir / "metadata.json",
    )

    groups = defaultdict(list)

    for row in records:
        groups[row["shard"]].append(row)

    buffers = {key: [] for key in TENSOR_KEYS}
    pending = []

    global_index = 0
    shard_index = 0

    with open(output_dir / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()

        def flush():
            nonlocal global_index, shard_index

            if not pending:
                return

            shard_name = f"shard_{shard_index:05d}.safetensors"

            tensors = {
                key: torch.stack(buffers[key])
                for key in TENSOR_KEYS
            }

            save_file(tensors, str(output_dir / shard_name))

            for offset, row in enumerate(pending):
                writer.writerow({
                    **row,
                    "index": global_index,
                    "shard": shard_name,
                    "offset": offset,
                })

                global_index += 1

            for key in TENSOR_KEYS:
                buffers[key].clear()

            pending.clear()
            shard_index += 1

        for shard_name, rows in tqdm(
            sorted(groups.items()),
            desc=output_dir.name,
        ):
            shard = load_file(str(SOURCE_DIR / shard_name))

            for row in rows:
                offset = int(row["offset"])

                for key in TENSOR_KEYS:
                    buffers[key].append(
                        shard[key][offset].clone()
                    )

                pending.append(row)

                if len(pending) == SHARD_SIZE:
                    flush()

            del shard

        flush()

    print(f"Saved: {global_index} images")
    print(f"Shards: {shard_index}")


def main():
    with open(SOURCE_DIR / "manifest.csv") as f:
        records = list(csv.DictReader(f))

    output_25 = SOURCE_DIR.with_name(SOURCE_DIR.name + "_25")
    output_50 = SOURCE_DIR.with_name(SOURCE_DIR.name + "_50")

    for path in (output_25, output_50):
        if path.exists():
            raise FileExistsError(path)

    d25, d50 = split_manifest(records)

    ids25 = {row["index"] for row in d25}
    ids50 = {row["index"] for row in d50}
    ids100 = {row["index"] for row in records}

    assert ids25 <= ids50 <= ids100

    print("\nDataset distribution:")

    counts = [
        Counter(row["label_name"] for row in dataset)
        for dataset in (d25, d50, records)
    ]

    print(f"{'Class':20s} {'D25':>8s} {'D50':>8s} {'D100':>8s}")

    for name in sorted(counts[2]):
        print(
            f"{name:20s}"
            f"{counts[0][name]:8d}"
            f"{counts[1][name]:8d}"
            f"{counts[2][name]:8d}"
        )

    print(
        f"{'Total':20s}"
        f"{len(d25):8d}"
        f"{len(d50):8d}"
        f"{len(records):8d}"
    )

    build_dataset(d25, output_25)
    build_dataset(d50, output_50)


if __name__ == "__main__":
    main()
