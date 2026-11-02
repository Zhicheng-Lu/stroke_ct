import numpy as np
from scipy.ndimage import affine_transform

class StrokeAugmentation:
    """Consistent in-plane augmentation of an H,W,D CT patch and its mask."""
    def __init__(self, flip_p=0.5, affine_p=0.65, noise_p=0.25, intensity_p=0.25):
        self.flip_p, self.affine_p = flip_p, affine_p
        self.noise_p, self.intensity_p = noise_p, intensity_p

    def __call__(self, image, mask, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        image = np.asarray(image, dtype=np.float32).copy()
        mask = np.asarray(mask, dtype=np.uint8).copy()
        if rng.random() < self.flip_p:
            image = image[:, ::-1, :]
            mask = mask[:, ::-1, :]
        if rng.random() < self.affine_p:
            angle = np.deg2rad(rng.uniform(-10, 10))
            scale = rng.uniform(0.92, 1.08)
            shift = rng.uniform(-8, 8, size=2)
            c, s = np.cos(angle), np.sin(angle)
            matrix = np.array([[c, -s], [s, c]]) / scale
            center = (np.array(image.shape[:2]) - 1) / 2
            offset = center - matrix @ center - shift
            out_image = np.empty_like(image)
            out_mask = np.empty_like(mask)
            for k in range(image.shape[2]):
                for cidx in range(image.shape[3]):
                    out_image[:, :, k, cidx] = affine_transform(
                        image[:, :, k, cidx], matrix, offset=offset,
                        output_shape=image.shape[:2], order=1, mode='constant', cval=0)
                out_mask[:, :, k] = affine_transform(mask[:, :, k], matrix, offset=offset,
                    output_shape=mask.shape[:2], order=0, mode='constant', cval=0)
            image, mask = out_image, out_mask
        if rng.random() < self.noise_p:
            image += rng.normal(0, rng.uniform(0.005, 0.025), image.shape).astype(np.float32)
        if rng.random() < self.intensity_p:
            image += rng.uniform(-0.035, 0.035)
        return np.ascontiguousarray(np.clip(image, 0, 1)), np.ascontiguousarray(mask)