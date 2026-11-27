"""Low-light: does gamma normalisation of the aligned face crop stabilise embeddings?"""
import numpy as np, math, os
from skimage import data
from mirror import *; from align import *
M = Models(os.path.join(os.path.dirname(__file__), '../../assets/models'))
im = data.astronaut().astype(np.float64)
LM = np.array([[203.8, 100.8], [244.5, 103.8], [223.0, 126.0], [205.0, 141.0], [244.5, 142.0]])
crop = similarity(TEMPLATE, LM)
def emb(img, correct):
    rgb = sample_rgb(rgb_to_nv21(img), 512, 512, 512, 0, *crop, 112)
    return M.embed(gamma_normalize(rgb) if correct else rgb)
def gamma_normalize(rgb, target=110.0):
    """Port of Dart _normalizeBrightness(): only brightens dark crops."""
    y = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).mean()
    if y >= 90 or y < 2: return rgb
    g = math.log(target / 255) / math.log(y / 255); g = min(1.0, max(0.35, g))
    lut = np.array([round(255 * (i / 255) ** g) for i in range(256)], np.uint8)
    return lut[rgb]
base = emb(im.astype(np.uint8), False)
rng = np.random.default_rng(0)
for k in (0.6, 0.4, 0.25, 0.15):
    dark = np.clip(im * k + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)   # darker + sensor noise
    print(f"brightness x{k}: sim raw={base @ emb(dark, False):.3f}  corrected={base @ emb(dark, True):.3f}")
print("normal light unchanged:", round(float(base @ emb(im.astype(np.uint8), True)), 4))
