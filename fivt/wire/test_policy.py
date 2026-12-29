"""Synthetic tests only; no desktop, network, or action APIs."""

import unittest

import numpy as np

if __package__:
    from . import policy
else:
    import policy


GREEN = (85, 204, 34, 255)
GRAY = (97, 97, 97, 255)


def board(scale=2):
    # A padded row stride, as can occur in a borrowed capture buffer.
    image = np.empty((168 * scale, 212 * scale + 8, 4), np.uint8)[:, :-8]
    image[:] = (33, 33, 33, 255)
    image[5 * scale : 11 * scale, 8 * scale : 15 * scale] = 255
    return image


def button(image, x, y, w, h, color):
    radius = min(w, h) // 10
    dy, dx = np.ogrid[:h, :w]
    dx = np.maximum(np.abs(dx + 0.5 - w / 2) - w / 2 + radius, 0)
    dy = np.maximum(np.abs(dy + 0.5 - h / 2) - h / 2 + radius, 0)
    image[y : y + h, x : x + w][dx**2 + dy**2 <= radius**2] = color
    return x + w // 2, y + h // 2


class PolicyTest(unittest.TestCase):
    def test_refit_and_loaded_weights(self):
        w, loss, accuracy = policy.train()
        self.assertLess(loss, 0.02)
        self.assertGreater(accuracy, 0.995)
        np.testing.assert_allclose(w, policy.WEIGHTS, rtol=0, atol=1e-7)
        rng = np.random.default_rng(823)
        pixels = rng.integers(256, size=(5000, 4), dtype=np.uint8)
        pixels[:, 3] = 255
        z = (pixels[:, :3].astype(float) - 128) / 64
        expected = w[0] + z @ w[1:4] + (z * z) @ w[4:] > 0
        np.testing.assert_array_equal(policy._green(pixels), expected)

    def test_scaled_fixture(self):
        for scale in (1, 2):
            for target in range(4):
                image = board(scale)
                for i in range(4):
                    center = button(
                        image,
                        (8 + 102 * (i % 2)) * scale,
                        (24 + 72 * (i // 2)) * scale,
                        94 * scale,
                        64 * scale,
                        GREEN if i == target else GRAY,
                    )
                    if i == target:
                        expected = center
                image.flags.writeable = False
                result = policy.decide(image)
                self.assertEqual(result, expected)
                self.assertEqual(tuple(map(type, result)), (int, int))

    def test_randomized_controls(self):
        rng = np.random.default_rng(824)
        for _ in range(200):
            image = board()
            # Different locations, sizes, pixel phases and capture-like tints.
            x, y = rng.integers([0, 28], [72, 236])
            w, h = rng.integers([40, 32], [132, 100])
            tint = rng.uniform()
            bgr = np.array(GREEN[:3]) + tint * np.array([13, -3, 63])
            bgr = np.rint(bgr + rng.integers(-12, 13, 3)).astype(int)
            button(image, 212, 72, 130, 82, GRAY)
            button(image, 240, 208, 120, 44, (220, 182, 25, 255))
            self.assertIsNone(policy.decide(image))
            expected = button(image, x, y, w, h, (*bgr, 255))
            if rng.integers(2):
                image = image[:, ::-1]
                expected = (image.shape[1] - x - w + w // 2, expected[1])
            self.assertEqual(policy.decide(image), expected)
            button(image, 235 if image.strides[1] > 0 else 20, 40, 88, 40, GREEN)
            self.assertIsNone(policy.decide(image))

    def test_abstain(self):
        image = board()
        for malformed in (None, image[..., :3], image[:, :, 0], image.astype(float), image[:0]):
            self.assertIsNone(policy.decide(malformed))
        image[30:120, 30:120] = (*GREEN[:3], 0)
        image[20:25, 20:25] = GREEN
        self.assertIsNone(policy.decide(image))
        # A one-pixel gutter between controls that a coarse grid alone misses.
        image = board()
        image[40:140, 40:240] = GREEN
        image[40:140, 141] = GRAY
        self.assertIsNone(policy.decide(image))
        self.assertIsNone(policy.decide(image.transpose(1, 0, 2)))
        image = board()
        image[40:160, 4:380] = GREEN
        image[45:61, 384:400] = GREEN
        self.assertIsNone(policy.decide(image))


if __name__ == "__main__":
    unittest.main()
