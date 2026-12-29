"""Pixel-only policy for the green-button fixture. Run this file to refit on CPU."""

import numpy as np

# Output of train(): bias, linear BGR, quadratic BGR. Fold the independent
# channel terms into three lookup tables; sigmoid(score) > 0.5 iff score > 0.
WEIGHTS = (
    -13.41910353,
    -13.36371963,
    20.73821865,
    -6.89112702,
    -12.26048162,
    -9.30945086,
    -3.27361205,
)
_z = (np.arange(256)[:, None] - 128) / 64
_B, _G, _R = (_z * WEIGHTS[1:4] + _z**2 * WEIGHTS[4:]).T.copy()


def _green(pixels):
    score = _B[pixels[..., 0]] + _G[pixels[..., 1]] + _R[pixels[..., 2]]
    return (score > -WEIGHTS[0]) & (pixels[..., 3] >= 128)


def decide(bgra):
    """Return the center (x, y) of one solid rounded control, or abstain."""
    if (
        not isinstance(bgra, np.ndarray)
        or bgra.dtype != np.uint8
        or bgra.ndim != 3
        or bgra.shape[2] != 4
    ):
        return None
    step = 4
    mask = _green(bgra[::step, ::step])
    ys, xs = np.nonzero(mask)
    if len(xs) < 16:
        return None
    left, right = int(xs.min()), int(xs.max())
    top, bottom = int(ys[0]), int(ys[-1])
    w, h = right - left + 1, bottom - top + 1
    # Reject sparse noise and separated controls, even if their union is dense.
    if min(w, h) < 4 or len(xs) < 0.94 * w * h:
        return None
    x, y = (left + right) * step // 2, (top + bottom) * step // 2
    # Full-resolution centerlines refine both edges and catch sub-grid gaps.
    cols = np.flatnonzero(_green(bgra[y]))
    rows = np.flatnonzero(_green(bgra[:, x]))
    if not cols.size or not rows.size:
        return None
    if cols[-1] - cols[0] + 1 != cols.size or rows[-1] - rows[0] + 1 != rows.size:
        return None
    # A second, smaller control might sit outside both centerlines.
    if cols[0] > left * step or cols[-1] < right * step:
        return None
    if rows[0] > top * step or rows[-1] < bottom * step:
        return None
    return int(cols[0] + cols.size // 2), int(rows[0] + rows.size // 2)


def _examples(seed, n):
    rng = np.random.default_rng(seed)
    # BGR: sRGB #22cc55 and an approximate wide-gamut capture rendition.
    centers = np.array([[85, 204, 34], [98, 201, 97]])
    positive = centers[rng.integers(2, size=n)] + rng.integers(-16, 17, (n, 3))
    gray = rng.integers(256, size=(n, 1)) + rng.integers(-8, 9, (n, 3))
    other = rng.integers(256, size=(4 * n, 3))
    # Leave a margin around the two positive clusters when sampling distractors.
    distances = np.abs(other[:, None] - centers).max(axis=2)
    other = other[distances.min(axis=1) > 40]
    pixels = np.vstack((positive, gray.clip(0, 255), other))
    z = (pixels - 128) / 64
    features = np.column_stack((np.ones(len(z)), z, z * z))
    return features, (np.arange(len(z)) < n).astype(float)


def train(n=1024, steps=12):
    """Fit seven logistic coefficients by regularized Newton updates."""
    x, y = _examples(724, n)
    val_x, val_y = _examples(725, n)
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(x @ w)))
        hessian = (x.T * (p * (1 - p))) @ x
        w -= np.linalg.solve(hessian + 0.1 * np.eye(len(w)), x.T @ (p - y) + 0.1 * w)
    scores = x @ w
    loss = np.mean(np.logaddexp(0, scores) - y * scores)
    accuracy = np.mean((val_x @ w > 0) == val_y)
    return w, float(loss), float(accuracy)


if __name__ == "__main__":
    weights, loss, accuracy = train()
    print("WEIGHTS =", tuple(weights.round(8).tolist()))
    print(f"train BCE: {np.log(2):.6f} -> {loss:.6f}; held-out accuracy: {accuracy:.4%}")
