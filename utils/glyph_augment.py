"""
Joint geometric augmentation of a glyph image and its SVG target.

The same similarity transform (scale / rotation / translation) plus a smooth
elastic displacement field is applied to the PNG and to every SVG coordinate,
so the pair stays aligned while the glyph shape varies between epochs. This
keeps the model from memorising the handful of fixed glyph outlines in small
datasets.

Only absolute M / L / C / A / Z path commands are supported (the format of the
training SVGs); anything else is returned unchanged.
"""

import re
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

VIEWBOX = 200.0
_TOKEN_RE = re.compile(r"[A-Za-z]|-?\d*\.?\d+(?:[eE][-+]?\d+)?")
_PATH_D_RE = re.compile(r'(\sd=")([^"]*)(")')
_ARGS_PER_CMD = {"M": 2, "L": 2, "C": 6, "A": 7, "Z": 0}


@dataclass
class GlyphAugmentConfig:
    prob: float = 0.0
    scale: float = 0.10       # scale ~ U(1 - scale, 1 + scale)
    rotate: float = 8.0       # degrees, ~ U(-rotate, rotate)
    translate: float = 0.08   # fraction of the canvas, per axis
    elastic_alpha: float = 4.0   # max displacement in viewBox units (0 disables)
    elastic_sigma: float = 25.0  # smoothness of the displacement field, viewBox units
    margin: float = 2.0          # transformed coordinates must stay inside [margin, 200 - margin]
    max_tries: int = 4

    @property
    def enabled(self) -> bool:
        return self.prob > 0


class _Field:
    """Smooth random displacement field defined on the viewBox."""

    GRID = 64

    def __init__(self, rng: np.random.Generator, alpha: float, sigma: float):
        g = self.GRID
        s = sigma * g / VIEWBOX
        fields = []
        for _ in range(2):
            f = ndi.gaussian_filter(rng.standard_normal((g, g)), s, mode="reflect")
            f /= np.abs(f).max() + 1e-8
            fields.append(f * alpha)
        self.dx, self.dy = fields

    def __call__(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scale = (self.GRID - 1) / VIEWBOX
        coords = np.stack([np.asarray(y) * scale, np.asarray(x) * scale])
        dx = ndi.map_coordinates(self.dx, coords, order=1, mode="nearest")
        dy = ndi.map_coordinates(self.dy, coords, order=1, mode="nearest")
        return dx, dy


class _Transform:
    def __init__(self, s: float, theta_deg: float, tx: float, ty: float, field: Optional[_Field]):
        self.s, self.theta_deg = s, theta_deg
        t = np.deg2rad(theta_deg)
        self.R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        self.t = np.array([tx, ty])
        self.c = np.array([VIEWBOX / 2, VIEWBOX / 2])
        self.field = field

    def forward(self, pts: np.ndarray) -> np.ndarray:
        """Map SVG points (N, 2) from source to augmented coordinates."""
        out = (pts - self.c) @ (self.s * self.R).T + self.c + self.t
        if self.field is not None:
            dx, dy = self.field(out[:, 0], out[:, 1])
            out = out + np.stack([dx, dy], axis=1)
        return out

    def inverse(self, pts: np.ndarray) -> np.ndarray:
        """Approximate inverse, used to sample the source image for each output pixel."""
        p = pts
        if self.field is not None:
            dx, dy = self.field(p[:, 0], p[:, 1])
            p = p - np.stack([dx, dy], axis=1)
        return (p - self.c - self.t) @ (self.R / self.s) + self.c


def _parse_path(d: str):
    tokens = _TOKEN_RE.findall(d)
    segs, i, cmd = [], 0, None
    while i < len(tokens):
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            if cmd == "Z":
                segs.append(("Z", []))
                continue
        if cmd not in _ARGS_PER_CMD or cmd == "Z":
            return None
        n = _ARGS_PER_CMD[cmd]
        args = tokens[i:i + n]
        if len(args) < n or any(a.isalpha() for a in args):
            return None
        segs.append((cmd, [float(a) for a in args]))
        i += n
        if cmd == "M":  # implicit repeats after a moveto are linetos
            cmd = "L"
    return segs


def _transform_paths(svg_str: str, tf: _Transform) -> Optional[str]:
    """Return the transformed SVG string, or None if unsupported / out of bounds."""
    parsed = []
    for m in _PATH_D_RE.finditer(svg_str):
        segs = _parse_path(m.group(2))
        if segs is None:
            return None
        parsed.append(segs)
    if not parsed:
        return None

    pts = []
    for segs in parsed:
        for cmd, a in segs:
            if cmd in ("M", "L", "C"):
                pts.extend(zip(a[0::2], a[1::2]))
            elif cmd == "A":
                pts.append((a[5], a[6]))
    new_pts = tf.forward(np.asarray(pts, dtype=float))
    return new_pts, parsed


def _format_paths(svg_str: str, parsed, new_pts: np.ndarray, tf: _Transform) -> str:
    it = iter(np.rint(new_pts).astype(int).tolist())
    new_ds = []
    for segs in parsed:
        parts = []
        for cmd, a in segs:
            if cmd == "Z":
                parts.append("Z")
            elif cmd == "A":
                x, y = next(it)
                rx, ry = max(1, round(a[0] * tf.s)), max(1, round(a[1] * tf.s))
                rot = round((a[2] + tf.theta_deg) % 360)
                parts.append(f"A{rx} {ry} {rot} {int(a[3])} {int(a[4])} {x} {y}")
            else:
                coords = " ".join(f"{x} {y}" for x, y in (next(it) for _ in range(len(a) // 2)))
                parts.append(f"{cmd}{coords}")
        new_ds.append(" ".join(parts))
    ds = iter(new_ds)
    return _PATH_D_RE.sub(lambda m: m.group(1) + next(ds) + m.group(3), svg_str)


def _background_fill(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    border = np.concatenate([arr[:8].reshape(-1, 3), arr[-8:].reshape(-1, 3),
                             arr[:, :8].reshape(-1, 3), arr[:, -8:].reshape(-1, 3)])
    med = np.median(border, axis=0)
    std = 0.5 * border.std(axis=0).mean()
    noise = ndi.gaussian_filter(rng.standard_normal(arr.shape[:2]), 6.0)
    noise *= std / (noise.std() + 1e-8)
    return np.clip(med[None, None, :] + noise[..., None], 0, 255)


def _warp_image(image: Image.Image, tf: _Transform, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    out_pts = np.stack([(xs.ravel() + 0.5) * VIEWBOX / w, (ys.ravel() + 0.5) * VIEWBOX / h], axis=1)
    src = tf.inverse(out_pts)
    sx = (src[:, 0] * w / VIEWBOX - 0.5).reshape(h, w)
    sy = (src[:, 1] * h / VIEWBOX - 0.5).reshape(h, w)
    inside = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    warped = np.stack([ndi.map_coordinates(arr[..., c], [sy, sx], order=1, mode="nearest")
                       for c in range(3)], axis=-1)
    if not inside.all():
        warped = np.where(inside[..., None], warped, _background_fill(arr, rng))
    return Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8))


def augment_glyph(
    image: Image.Image,
    svg_str: str,
    cfg: GlyphAugmentConfig,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[Image.Image, str]:
    """Randomly augment an aligned (image, svg) pair; returns the inputs unchanged on failure."""
    rng = rng or np.random.default_rng()
    if not cfg.enabled or rng.random() >= cfg.prob:
        return image, svg_str

    strength = 1.0
    for _ in range(cfg.max_tries):
        s = 1.0 + rng.uniform(-cfg.scale, cfg.scale) * strength
        theta = rng.uniform(-cfg.rotate, cfg.rotate) * strength
        tx, ty = rng.uniform(-cfg.translate, cfg.translate, size=2) * VIEWBOX * strength
        field = _Field(rng, cfg.elastic_alpha * strength, cfg.elastic_sigma) if cfg.elastic_alpha > 0 else None
        tf = _Transform(s, theta, tx, ty, field)

        res = _transform_paths(svg_str, tf)
        if res is None:
            return image, svg_str
        new_pts, parsed = res
        lo, hi = cfg.margin, VIEWBOX - cfg.margin
        if new_pts.min() >= lo and new_pts.max() <= hi:
            return _warp_image(image, tf, rng), _format_paths(svg_str, parsed, new_pts, tf)
        strength *= 0.5
    return image, svg_str
