# Install separately: pip install clean-fid==0.1.35

from pathlib import Path
from importlib.metadata import version
import time

import numpy as np
import pandas as pd
import torch
from cleanfid import fid
from cleanfid.features import build_feature_extractor
from threadpoolctl import threadpool_limits

ROOT = Path('/kaggle/input/datasets/panikapavlov/generated-lungs')
OUTPUT_DIR = Path('/kaggle/working/metrics')
REAL_DIR = ROOT / 'D100' / 'D100'
TRASH_FILE = ROOT / 'trash.txt'
MODEL_SIZES = (10, 20, 30)
DATASET_SIZES = (25, 50, 100)
BATCH_SIZE = 64
NUM_WORKERS = 4
KID_SUBSETS = 100
KID_SUBSET_SIZE = 1000
SEED = 42
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
MODE = 'clean'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print('Device:', DEVICE)
print('Clean-FID:', version('clean-fid'))

datasets = {}
missing = []

for m in MODEL_SIZES:
    for d in DATASET_SIZES:
        name = f'M{m}D{d}'
        path = ROOT / name / 'generated' / f'model{m}M_dataset{d}' / 'images'
        if path.is_dir():
            datasets[(m, d)] = path
        else:
            missing.append(name)

assert REAL_DIR.is_dir(), REAL_DIR
assert datasets, 'No generated image directories found'
trash = set(TRASH_FILE.read_text().splitlines())
real_images = sorted(REAL_DIR.glob('*.png'))
reference_images = [path for path in real_images if path.name not in trash]

print('Original images:', len(real_images))
print('Excluded images:', len(real_images) - len(reference_images))
print('Reference images:', len(reference_images))

for (m, d), path in datasets.items():
    count = len(list(path.glob('*.png')))
    print(f'M{m}D{d}: {count}')

print('Missing:', missing)

extractor = build_feature_extractor(MODE, DEVICE, use_dataparallel=False)

def extract_features(path, name):
    features = fid.get_folder_features(str(path), extractor, num_workers=NUM_WORKERS, batch_size=BATCH_SIZE, device=DEVICE, mode=MODE, description=name)
    return features

from tempfile import TemporaryDirectory

start = time.perf_counter()
with TemporaryDirectory(dir='/kaggle/working') as directory:
    reference_dir = Path(directory)
    for path in reference_images:
        (reference_dir / path.name).symlink_to(path)
    real_features = extract_features(reference_dir, 'D100 real')
np.save(OUTPUT_DIR / 'D100_features.npy', real_features)

real_mean = real_features.mean(axis=0)
real_cov = np.cov(real_features, rowvar=False)
print(f'Reference: {time.perf_counter() - start:.2f} s')

def compute_metrics(features):
    mean = features.mean(axis=0)
    cov = np.cov(features, rowvar=False)
    fid_score = fid.frechet_distance(real_mean, real_cov, mean, cov)

    np.random.seed(SEED)
    kid_scores = np.array([fid.kernel_distance(real_features, features, num_subsets=1, max_subset_size=KID_SUBSET_SIZE) for _ in range(KID_SUBSETS)])

    return float(fid_score), float(kid_scores.mean()), float(kid_scores.std())

results = []

with threadpool_limits(limits=4, user_api='blas'):
    for (m, d), path in datasets.items():
        name = f'M{m}D{d}'
        start = time.perf_counter()
        features = extract_features(path, name)
        np.save(OUTPUT_DIR / f'{name}_features.npy', features)

        fid_score, kid_mean, kid_std = compute_metrics(features)
        results.append(dict(model=m, dataset=d, fid=fid_score, kid_mean=kid_mean, kid_std=kid_std, n_real=len(real_features), n_generated=len(features)))
        pd.DataFrame(results).to_csv(OUTPUT_DIR / 'metrics.csv', index=False)

        print(f'{name}: FID={fid_score:.6f}, KID={kid_mean:.8f} ± {kid_std:.8f}, time={time.perf_counter() - start:.2f} s')

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
print('Saved:', OUTPUT_DIR / 'metrics.csv')