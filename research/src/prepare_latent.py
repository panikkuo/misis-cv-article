from pathlib import Path
import csv
import json

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from diffusers import AutoencoderKL
from safetensors.torch import save_file
from tqdm import tqdm


DATA_ROOT = Path("data/COVID-19_Radiography_Dataset")
VAE_DIR = Path("VAE/sd-vae-ft-mse")
OUTPUT_DIR = Path("data/latents_sd_vae_ft_mse_256")
TRASH_FILE = Path("trash.txt")

IMAGE_SIZE = 256
BATCH_SIZE = 8
SHARD_SIZE = 1024
NUM_WORKERS = 4

CLASS_TO_IDX = {
    "COVID": 0,
    "Lung_Opacity": 1,
    "Normal": 2,
    "Viral Pneumonia": 3,
}


class XRayDataset(Dataset):
    def __init__(self):
        trash = set(TRASH_FILE.read_text().splitlines())

        self.records = []

        for class_name, label in CLASS_TO_IDX.items():
            for path in sorted((DATA_ROOT / class_name / "images").glob("*.png")):
                if path.name not in trash:
                    self.records.append((path, label, class_name))

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label, class_name = self.records[index]

        image = Image.open(path).convert("RGB")
        image = self.transform(image)

        return image, label, str(path.relative_to(DATA_ROOT)), class_name


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = XRayDataset()

    print("Device:", device)
    print("Images:", len(dataset))

    for class_name, label in CLASS_TO_IDX.items():
        count = sum(x[1] == label for x in dataset.records)
        print(f"{class_name}: {count}")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    vae = AutoencoderKL.from_pretrained(VAE_DIR).to(device).eval()
    vae.requires_grad_(False)

    scaling_factor = float(vae.config.scaling_factor)

    metadata = {
        "vae": "stabilityai/sd-vae-ft-mse",
        "image_size": IMAGE_SIZE,
        "latent_shape": [4, 32, 32],
        "scaling_factor": scaling_factor,
        "class_to_idx": CLASS_TO_IDX,
    }

    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    manifest = open(
        OUTPUT_DIR / "manifest.csv",
        "w",
        newline="",
    )
    writer = csv.writer(manifest)

    writer.writerow([
        "index",
        "source_path",
        "label_id",
        "label_name",
        "shard",
        "offset",
    ])

    means = []
    logvars = []
    labels = []
    paths = []
    classes = []

    global_index = 0
    shard_index = 0

    def flush():
        nonlocal means, logvars, labels, paths, classes
        nonlocal global_index, shard_index

        if not labels:
            return

        shard_name = f"shard_{shard_index:05d}.safetensors"

        save_file(
            {
                "mean": torch.cat(means),
                "logvar": torch.cat(logvars),
                "labels": torch.tensor(labels),
            },
            str(OUTPUT_DIR / shard_name),
        )

        for offset, (path, label, class_name) in enumerate(
            zip(paths, labels, classes)
        ):
            writer.writerow([
                global_index,
                path,
                label,
                class_name,
                shard_name,
                offset,
            ])
            global_index += 1

        means = []
        logvars = []
        labels = []
        paths = []
        classes = []

        shard_index += 1

    with torch.inference_mode():
        for images, batch_labels, batch_paths, batch_classes in tqdm(
            loader,
            total=len(loader),
        ):
            images = images.to(device, non_blocking=True)

            posterior = vae.encode(images).latent_dist

            means.append(posterior.mean.cpu())
            logvars.append(posterior.logvar.cpu())

            labels.extend(batch_labels.tolist())
            paths.extend(batch_paths)
            classes.extend(batch_classes)

            if len(labels) >= SHARD_SIZE:
                flush()

    flush()
    manifest.close()

    print("Saved:", global_index, "images")
    print("Shards:", shard_index)


if __name__ == "__main__":
    main()