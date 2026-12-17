"""Ground truth: which pixels hold *real* unusual physics (novelty).

The datasets come without labels, so we define novelty from the complete, noise-free recording:
a pixel is novel when its spectrum is far from the sample's typical behaviour. "Far" is a robust
distance (Minimum Covariance Determinant) in a 6-component PCA space of the compressed spectra.
The rarest 3 % of pixels are novel.

- cAFM: this marks the planted defects (the big high-current defect and the small ones).
- PbTiO3: this marks rare domain regions whose hysteresis loops differ from the majority.

The robot never sees this. It is used only to grade results. Row 0 is excluded everywhere: the
recordings contain start-of-scan artifacts there, which are not physics.
"""
from functools import lru_cache

import numpy as np
from scipy import ndimage
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA

from .scope import RealisticScope

NOVEL_FRACTION = 0.03
BORDERLINE_FRACTION = 0.15      # the next 12 %: real, moderately unusual physics
SKIP_ROWS = 1


def compress(X, a0):
    """Squash large values so a single huge feature does not dominate (works for loops and I-V)."""
    return np.arcsinh(X / (0.5 * a0))


@lru_cache(maxsize=None)
def novelty_truth(dataset):
    """Returns (novel_mask[R,C] bool, rarity[R,C] float, region_labels[R,C] int, n_regions)."""
    S = RealisticScope(dataset).all_clean()
    R, C, N = S.shape
    X = S[SKIP_ROWS:].reshape(-1, N)
    a0 = np.median(np.percentile(X, 95, 1) - np.percentile(X, 5, 1))
    Z = compress(X, a0)
    Z = (Z - Z.mean(0)) / Z.std()
    P = PCA(6, random_state=0).fit_transform(Z)
    mcd = MinCovDet(random_state=0, support_fraction=0.75).fit(P)
    r = np.sqrt(mcd.mahalanobis(P))
    rarity = np.full((R, C), np.nan)
    rarity[SKIP_ROWS:] = r.reshape(R - SKIP_ROWS, C)
    novel = np.nan_to_num(rarity, nan=-1) > np.nanpercentile(rarity, 100 * (1 - NOVEL_FRACTION))
    labels, n = ndimage.label(novel)
    return novel, rarity, labels, int(n)


@lru_cache(maxsize=None)
def pixel_category(dataset):
    """0 = ordinary, 1 = borderline (real, moderately unusual), 2 = novel (rarest 3 %)."""
    novel, rarity, _, _ = novelty_truth(dataset)
    cat = np.zeros(novel.shape, int)
    cat[np.nan_to_num(rarity, nan=-1) > np.nanpercentile(rarity, 100 * (1 - BORDERLINE_FRACTION))] = 1
    cat[novel] = 2
    return cat
