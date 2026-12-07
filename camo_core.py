"""
camo_core.py - the problem: To make a moth hide on a tree trunk.

Genome - All numbers are in between 0 and 1, so it is applicable at any image size:
    [x, y, angle, scale]                               -> 4-D problem: only places the moth
    [x, y, angle, scale, brightness, warmth]           -> 6-D problem: the moth may also change its colour
    [x, y, angle, scale, brightness, warmth, blend]    -> 7-D problem: the moth may also fade towards the bark pattern underneath it.

The Fitness of the moth is related to "conspicuousness" which is how easy is the moth is to see. Lower = Better Hidden.
It takes a picture of the moth and compares its pixels with the bark around the moth:
    lum    : The difference in brightness (5 points of the brightness distribution, in CIELAB L)
    chroma : The average difference in colour(CIELAB a and b)
    edge   : difference of edge strength (rough / textured surface)
    bark   : Part of the ring that is NOT bark (leaves or sky) - holds the moth on the trunk of the tree.

The four parts are each recorded in weights for easy reference and finding.
"""

import os
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

# The photos are searched from the same folder as this file.
HERE = os.path.dirname(os.path.abspath(__file__))
BG_PATH = os.path.join(HERE, "Tree_with_bark.jpg")       # the tree photo
MOTH_PATH = os.path.join(HERE, "moth.jpg")               # the moth picture
SCALE_MIN, SCALE_MAX = 0.5, 1.4          # the moth can be 0.5x to 1.4x its base size
BLEND_MAX = 0.6                          # 7-D gene: The moth could become faded by at most this fraction towards the bark below it (0.6).
WEIGHTS = dict(lum=1.0, chroma=1.0, edge=2.0, bark=100.0)   # What part each is worth in the fitness function
QUANTILES = [10, 30, 50, 70, 90]         # Compare brightness distribution at 5 points of the brightness distribution


# colour
def srgb_to_lab(rgb):
    """Convert regular screen colors (sRGB, 0..255) to CIELAB.
    Distances in CIELAB are more similar to what humans feel as "different", than distances in RGB."""
    c = np.asarray(rgb, np.float32) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)       # removing the screen's gamma curve
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    xyz = (c @ m.T) / np.array([0.95047, 1.0, 1.08883], np.float32)           # RGB -> XYZ, scaled to white point
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def tint(px, brightness, warmth):
    """6-D feature: allow moth to change colour, brightness and warmth (these values are in the range 0 to 1)."""
    out = px * (0.6 + 0.8 * brightness)                    # brightness: multiply all colours by 0.6 (darker), 1.4 (lighter)
    shift = (warmth - 0.5) * 60                             # warmth: more red -warm, more blue -cool
    out[..., 0] += shift
    out[..., 2] -= shift
    return np.clip(out, 0, 255)


class Scene:
    """Tree picture and moth cut-out.
    factor=0.5 shrinks the photo to half size (fast, used by all the optimisers).
    factor=1.0 is the full size (used for the final pictures)."""

    def __init__(self, factor=0.5, moth_h=150):
        bg = Image.open(BG_PATH).convert("RGB")
        if factor != 1:
            bg = bg.resize((int(bg.width * factor), int(bg.height * factor)), Image.LANCZOS)
        self.bg, self.factor = bg, factor
        self.W, self.H = bg.size
        self.arr = np.asarray(bg).astype(np.float32)                 # photo as a number array
        self.lab = srgb_to_lab(self.arr)                              # photo in CIELAB colours
        self.grad = np.hypot(*np.gradient(ndimage.gaussian_filter(self.arr.mean(2), 1)))   # edge strength at every pixel
        r, g, b = self.arr[..., 0], self.arr[..., 1], self.arr[..., 2]
        # "Not bark" mask: bark is dark grey/brown, while leaves are green or bright and sky is blue or bright.
        self.not_bark = ((self.arr.mean(2) > 120) | (g > r + 8) | (b > r + 12)).astype(np.float32)
        self.pad = max(6, int(20 * factor))                           # width of the ring around the moth, in pixels
        self._load_moth(int(moth_h * factor))

    def _load_moth(self, height):
        # Cut the moth out of its white paper background and resize it.
        moth = Image.open(MOTH_PATH).convert("RGB").rotate(-90, expand=True)   # the scan is sideways, so turn it
        m = np.asarray(moth).astype(np.float32)
        sat = m.max(2) - m.min(2)                                              # how colourful each pixel is
        mask = ~((m.min(2) > 150) & (sat < 60))                                # paper = bright AND not colourful, so anything else = moth
        lab, n = ndimage.label(ndimage.binary_opening(mask, iterations=3))     # find separate blobs (removes specks)
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        mask = ndimage.binary_fill_holes(lab == 1 + int(np.argmax(sizes)))     # keep the biggest blob = the moth, fill holes in it
        mask_img = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))   # smooth the edge
        ys, xs = np.where(np.asarray(mask_img) > 0)
        box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)                 # tight box around the moth
        moth, mask_img = moth.crop(box), mask_img.crop(box)
        r = height / moth.size[1]
        size = (int(moth.size[0] * r), height)
        self.moth, self.mask = moth.resize(size, Image.LANCZOS), mask_img.resize(size, Image.LANCZOS)

    def place(self, genome):
        """Turn a genome into: the moth picture, its mask, and where its top-left corner goes on the photo."""
        gx, gy, ga, gs = np.clip(genome[:4], 0, 1)
        scale = SCALE_MIN + gs * (SCALE_MAX - SCALE_MIN)                      # genome number -> real size
        angle = (ga - 0.5) * 360                                              # genome number -> real angle (-180..180 degrees)
        size = (max(8, int(self.moth.size[0] * scale)), max(8, int(self.moth.size[1] * scale)))
        mo = self.moth.resize(size).rotate(angle, expand=True)
        mk = self.mask.resize(size).rotate(angle, expand=True)
        w, h = mo.size
        # Keep the moth at least one ring-width away from the photo border.
        # Without this margin the ring around the moth would be cut off at the photo edge, which could give edge positions an unfairly good (low) score.
        p = self.pad
        top = int(p + gy * max(1, self.H - h - 2 * p))
        left = int(p + gx * max(1, self.W - w - 2 * p))
        return mo, mk, top, left

    def _blend(self, mo, top, left, g):
        """7-D gene: fades the moth towards the real bark under it, by 0 .. BLEND_MAX."""
        h, w = mo.shape[:2]
        patch = self.arr[top:top + h, left:left + w]          # the piece of bark directly under the moth
        if patch.shape != mo.shape:                           # safety check: do nothing if the pieces do not line up
            return mo
        b = BLEND_MAX * g                                     # how much to fade (0 = not at all)
        return (1 - b) * mo + b * patch

    def fitness(self, genome, weights=WEIGHTS):
        """THE FITNESS FUNCTION. Returns how easy the moth is to see (lower = better hidden)."""
        mo, mk, top, left = self.place(genome)
        w, h = mo.size
        k = np.asarray(mk) > 128                              # True for pixels that belongs to moth
        if k.sum() < 30:                                      # if moth is too small to judge -> very bad score
            return 1e3
        mo = np.asarray(mo).astype(np.float32)
        if len(genome) > 4:                                   # 6-D or 7-D: apply the colour change
            mo = tint(mo, float(np.clip(genome[4], 0, 1)), float(np.clip(genome[5], 0, 1)))
        if len(genome) > 6:                                   # 7-D: apply the fade towards the bark
            mo = self._blend(mo, top, left, float(np.clip(genome[6], 0, 1)))
        p = self.pad
        # Cut out the area around the moth and mark the ring (the area around the moth box, without the box itself).
        y0, y1 = max(0, top - p), min(self.H, top + h + p)
        x0, x1 = max(0, left - p), min(self.W, left + w + p)
        ring = np.ones((y1 - y0, x1 - x0), bool)
        ring[top - y0: top - y0 + h, left - x0: left - x0 + w] = False
        if ring.sum() < 30:
            return 1e3
        ml, rl = srgb_to_lab(mo[k]), self.lab[y0:y1, x0:x1][ring]            # colours of the moth and of the ring
        # Part 1 - brightness: 5 points of the brightness distribution of moth and ring.
        lum = np.abs(np.percentile(ml[:, 0], QUANTILES) - np.percentile(rl[:, 0], QUANTILES)).mean()
        # Part 2 - colour: distance between the average colour of moth and ring.
        chroma = np.linalg.norm(ml[:, 1:].mean(0) - rl[:, 1:].mean(0))
        # Part 3 - texture: difference in average edge strength. The moth mask is shrunk a little first (erosion), so the cut-out edge of the moth is not counted.
        mg = np.hypot(*np.gradient(ndimage.gaussian_filter(mo.mean(2), 1)))
        ke = ndimage.binary_erosion(k, iterations=2)
        edge = abs(mg[ke].mean() - self.grad[y0:y1, x0:x1][ring].mean()) if ke.sum() > 10 else 0.0
        # Part 4 - location: What percentage of the ring is not made of bark?
        off_bark = self.not_bark[y0:y1, x0:x1][ring].mean()
        return (weights["lum"] * lum + weights["chroma"] * chroma +
                weights["edge"] * edge + weights["bark"] * off_bark)

    def render(self, genome):
        """Paste the moth (with its colour change and fade, if the genome has them) onto the photo -> picture."""
        mo, mk, top, left = self.place(genome)
        if len(genome) > 4:
            arr = tint(np.asarray(mo).astype(np.float32),
                       float(np.clip(genome[4], 0, 1)), float(np.clip(genome[5], 0, 1)))
            if len(genome) > 6:
                arr = self._blend(arr, top, left, float(np.clip(genome[6], 0, 1)))
            mo = Image.fromarray(arr.astype(np.uint8))
        out = self.bg.copy()
        out.paste(mo, (left, top), mk)
        return out

    def moth_region(self, genome):
        """Return a True/False picture where the True portion corresponds to the position of the moth."""
        _, mk, top, left = self.place(genome)
        canvas = Image.new("L", (self.W, self.H), 0)
        canvas.paste(mk, (left, top))
        return np.asarray(canvas) > 128


# second opinion check
class BarkModel:
    """Second-opinion check (a different measure from the fitness, but not fully independent): Is the moth patch UNUSUAL?
    compared to actual bark patches?

    Many bark-only patches are sampled from the photo. Each patch is described by 5 numbers:
    average brightness (L), average a, average b, variation of brightness and average edge strength.
    The moth patch gets the same 5 numbers. It is measured on the finished picture (moth pasted onto the photo), so the edges of the cut-out count too.
    The anomaly score is the Mahalanobis distance from the bark patches: LOWER = MORE BARK-LIKE.
    Limits: it is not optimized, however it has similar colour measurements to the fitness, and
    Can't see WHERE the moth is - so it's a second opinion rather than a real predator."""

    def __init__(self, scene, n=500, seed=0):
        rng = np.random.default_rng(seed)
        feats = []
        while len(feats) < n:
            side = int(rng.integers(int(20 * scene.factor * 2), int(50 * scene.factor * 2)))     # random patch size
            x, y = int(rng.integers(0, scene.W - side)), int(rng.integers(0, scene.H - side))   # random patch position
            if scene.not_bark[y:y + side, x:x + side].mean() > 0.02:       # skip patches that contain leaves or sky
                continue
            lab = scene.lab[y:y + side, x:x + side].reshape(-1, 3)
            g = scene.grad[y:y + side, x:x + side]
            feats.append(self._features(lab, g.ravel()))
        feats = np.array(feats)
        self.mu = feats.mean(0)                                            # average bark patch
        self.inv = np.linalg.inv(np.cov(feats.T) + 1e-6 * np.eye(feats.shape[1]))   # how the 5 numbers vary together
        self.bark_scores = np.array([self._d(f) for f in feats])
        self.threshold = float(np.percentile(self.bark_scores, 95))        # 95% of real bark patches score below this

    @staticmethod
    def _features(lab, grad):
        # The 5 numbers that describe one  patch.
        return np.array([lab[:, 0].mean(), lab[:, 1].mean(), lab[:, 2].mean(), lab[:, 0].std(), grad.mean()])

    def _d(self, f):
        # Mahalanobis distance: how far a patch is from the average bark patch.
        d = f - self.mu
        return float(np.sqrt(d @ self.inv @ d))

    def score(self, scene, genome):
        # Anomaly score of the moth in the finished picture.
        comp = np.asarray(scene.render(genome)).astype(np.float32)
        region = scene.moth_region(genome)
        grad = np.hypot(*np.gradient(ndimage.gaussian_filter(comp.mean(2), 1)))
        return self._d(self._features(srgb_to_lab(comp)[region], grad[region]))


SCENE = Scene(0.5)      # the half-size scene used by all the optimisers (fast)