"""Constants, paths and seeding shared by all scripts of the Re-conditioning study."""
from dataclasses import dataclass
from pathlib import Path
import os
import random
import sys

HERE = Path(__file__).resolve().parent
GINTO_DIR = HERE.parent
for path in (GINTO_DIR, GINTO_DIR.parent):      # GINTO modules and the multipinn package
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RE0 = 50.0        # Reynolds number of the base network; s = Re / RE0
SEED = 256        # the repository default: one seed for the points and for every run
TRAIN_IDS = tuple(range(1, 13))
TEST_IDS = (13, 14, 15)


@dataclass(frozen=True)
class ReRange:
    low: float
    high: float
    reference: tuple      # Reynolds numbers of the FEM reference


# The two ranges of the study. They share the base network and the point coordinates.
RANGES = {
    're1-50': ReRange(1.0, 50.0, (1, 5, 10, 20, 30, 40, 50)),
    're10-150': ReRange(10.0, 150.0, (10, 20, 30, 40, 50, 75, 100, 125, 150)),
}

# Everything that is computed goes here (not tracked by git).
RESULTS = Path(os.environ.get('RELORA_RESULTS', GINTO_DIR / 'results_relora'))
POINTS = RESULTS / 'points'
REFERENCE = RESULTS / 'reference'
RUNS = RESULTS / 'runs'


def seed_everything(seed):
    """Seed all generators and force deterministic CUDA kernels."""
    import numpy as np
    import torch
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
