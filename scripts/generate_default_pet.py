"""Deterministic sprite generator for the customized default desktop pet.

Builds `assets/pets/default/` from the extracted video prototype library under
`asset/` with the following visual customizations:
- Prototype character: `asset/角色9-3/` (72x72 exact 1:1 native pixel grid).
- Hair: Multi-tone glossy obsidian black with original green hairpin accent preserved.
- Glasses: `角色16-2`'s rounded-octagonal jet-black, lensless glasses frame.
- Outfit: Transplanted `角色9-1` pure-white collared shirt (with cool blue-grey shading)
  + clean `角色9-3` tailored black pants & dark shoes (trench-coat tails removed).
- 8 States (3 base + 5 custom actions adapted from existing `asset/` characters):
  1. `idle` (待机, 7f, loop)
  2. `interact` (互动, 8f -> idle)
  3. `sleep` (睡觉, 6f, loop)
  4. `archery` (彩蛋1, 8f -> idle) — handcrafted wooden recurve bow + arrow + `角色8-1` crimson reticle
  5. `sun_umbrella` (彩蛋2, 8f -> idle) — `角色7-5` adapted sky-blue parasol + `角色7-1` `> <` squint
  6. `bike_fall` (彩蛋3, 10f -> idle) — custom mint-teal pixel bicycle (spoked wheels + basket) + `角色10-4` sit-fall + `角色11-4` dizzy stars
  7. `reading` (彩蛋4, 8f, loop) — `角色16-2` book + `角色14-4` hold + `角色16-1` lowered gaze & `...` bubble
  8. `badminton` (彩蛋5, 8f -> idle) — `角色2-4` jump smash cadence + enlarged slim-frame racket + `角色14-4` crescent smash arc

Usage (from `pixel_desktop_pet/`):
    python -B scripts/generate_default_pet.py --verify
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import deque
from pathlib import Path
from typing import Final, Sequence

import numpy as np
from PIL import Image

# Ensure `pixel_desktop_pet/` is importable regardless of working directory.
_PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.asset_protocol import (  # noqa: E402
    DEFAULT_FRAME_SIZE,
    DEFAULT_PET_ID,
    DEFAULT_STATE,
    MANIFEST_FILENAME,
    V2_SCHEMA_VERSION,
    format_frame_filename,
    get_pet_dir,
)

ASSET_LIBRARY_DIR: Final[Path] = _PROJECT_ROOT / "asset"
SOURCE_CHAR_DIR: Final[Path] = ASSET_LIBRARY_DIR / "角色9-3"
SOURCE_162_DIR: Final[Path] = ASSET_LIBRARY_DIR / "角色16-2"
SOURCE_141_DIR: Final[Path] = ASSET_LIBRARY_DIR / "角色14-1"
SOURCE_75_DIR: Final[Path] = ASSET_LIBRARY_DIR / "角色7-5"

NATIVE_PITCH: Final[float] = 40.0 / 9.0
CANVAS_WIDTH: Final[int] = DEFAULT_FRAME_SIZE[0]   # 72
CANVAS_HEIGHT: Final[int] = DEFAULT_FRAME_SIZE[1]  # 72

PET_NAME: Final[str] = "黑发白衬衣眼镜娘 (专属像素桌宠)"
PET_DESCRIPTION: Final[str] = (
    "以角色9-3为原型提取的72x72原生像素序列帧：黑发丸子头与绿色发卡、"
    "角色16-2无镜片黑框眼镜、移植角色9-1纯白带阴影衬衣与干净黑裤，"
    "包含待机/互动/睡觉以及由同源素材适配的射箭/怕晒打伞/骑车摔倒/读书/打羽毛球共8组动作。"
)

# Exact 15x7 rounded-octagonal jet-black lensless glasses frame copied from 角色16-2
GLASSES_162_COORDS: Final[tuple[tuple[int, int], ...]] = (
    # Top rims (dy=0)
    (2, 0), (3, 0), (4, 0),            (10, 0), (11, 0), (12, 0),
    # Upper chamfers (dy=1)
    (1, 1), (5, 1),                    (9, 1),  (13, 1),
    # Upper vertical sides (dy=2)
    (0, 2), (6, 2),                    (9, 2),  (14, 2),
    # Mid sides + 2px jet-black nose bridge (dy=3)
    (0, 3), (6, 3), (7, 3), (8, 3),    (9, 3),  (14, 3),
    # Lower vertical sides (dy=4)
    (0, 4), (6, 4),                    (9, 4),  (14, 4),
    # Lower chamfers (dy=5)
    (1, 5), (5, 5),                    (10, 5), (13, 5),
    # Bottom rims (dy=6)
    (2, 6), (3, 6), (4, 6),            (11, 6), (12, 6),
)

FRAME_BLACK: Final[np.ndarray] = np.array([11, 10, 16], dtype=np.uint8)
SKIN_MAIN: Final[np.ndarray] = np.array([246, 224, 208], dtype=np.uint8)
SKIN_BLUSH: Final[np.ndarray] = np.array([240, 186, 176], dtype=np.uint8)
SKIN_FOREHEAD_SHADOW: Final[np.ndarray] = np.array([224, 184, 170], dtype=np.uint8)

# User-refined pure-white shirt + slender dark charcoal-plum trousers (exact RGBA from user asset)
O: Final[tuple[int, int, int, int]] = (27, 28, 38, 255)
W0: Final[tuple[int, int, int, int]] = (248, 251, 250, 255)
W1: Final[tuple[int, int, int, int]] = (236, 242, 239, 255)
W2: Final[tuple[int, int, int, int]] = (221, 228, 232, 255)
W3: Final[tuple[int, int, int, int]] = (192, 202, 210, 255)
W4: Final[tuple[int, int, int, int]] = (158, 169, 182, 255)
W5: Final[tuple[int, int, int, int]] = (125, 136, 151, 255)
WB: Final[tuple[int, int, int, int]] = (78, 88, 104, 255)
NK: Final[tuple[int, int, int, int]] = (210, 162, 141, 255)
SK: Final[tuple[int, int, int, int]] = (246, 224, 208, 255)
K0: Final[tuple[int, int, int, int]] = (61, 64, 76, 255)
K1: Final[tuple[int, int, int, int]] = (50, 53, 64, 255)
K2: Final[tuple[int, int, int, int]] = (38, 40, 50, 255)
K3: Final[tuple[int, int, int, int]] = (57, 47, 61, 255)
K4: Final[tuple[int, int, int, int]] = (17, 14, 20, 255)
SH: Final[tuple[int, int, int, int]] = (58, 61, 72, 255)

OUTFIT_PAL: Final[dict[str, tuple[int, int, int, int]]] = {
    "O": O, "W": W0, "L": W1, "S": W2, "D": W3, "M": W4, "G": W5, "B": WB,
    "N": NK, "P": SK, "K": K0, "k": K1, "d": K2, "p": K3, "z": K4, "s": SH,
}

# Exact 12x6 pixel-for-pixel RGBA table of user-refined white shirt (raw x=15..26, y=28..33)
USER_SHIRT_RGBA: Final[np.ndarray] = np.array(
    [
        [(39, 43, 56, 255), (192, 202, 210, 255), (236, 242, 239, 255), (248, 251, 250, 255), (248, 251, 250, 255), (248, 251, 250, 255), (210, 162, 141, 255), (248, 251, 250, 255), (248, 251, 250, 255), (236, 242, 239, 255), (158, 169, 182, 255), (27, 28, 38, 255)],
        [(192, 202, 210, 255), (236, 242, 239, 255), (158, 169, 182, 255), (248, 251, 250, 255), (248, 251, 250, 255), (192, 202, 210, 255), (78, 88, 104, 255), (158, 169, 182, 255), (248, 251, 250, 255), (236, 242, 239, 255), (158, 169, 182, 255), (27, 28, 38, 255)],
        [(192, 202, 210, 255), (221, 228, 232, 255), (158, 169, 182, 255), (236, 242, 239, 255), (248, 251, 250, 255), (236, 242, 239, 255), (248, 251, 250, 255), (158, 169, 182, 255), (248, 251, 250, 255), (221, 228, 232, 255), (158, 169, 182, 255), (4, 0, 0, 255)],
        [(158, 169, 182, 255), (192, 202, 210, 255), (125, 136, 151, 255), (236, 242, 239, 255), (236, 242, 239, 255), (221, 228, 232, 255), (78, 88, 104, 255), (158, 169, 182, 255), (236, 242, 239, 255), (192, 202, 210, 255), (125, 136, 151, 255), (7, 0, 0, 255)],
        [(27, 28, 38, 255), (27, 28, 38, 255), (192, 202, 210, 255), (236, 242, 239, 255), (236, 242, 239, 255), (192, 202, 210, 255), (27, 28, 38, 255), (158, 169, 182, 255), (236, 242, 239, 255), (192, 202, 210, 255), (27, 28, 38, 255), (1, 0, 0, 255)],
        [(27, 28, 38, 255), (27, 28, 38, 255), (27, 28, 38, 255), (192, 202, 210, 255), (221, 228, 232, 255), (27, 28, 38, 255), (27, 28, 38, 255), (27, 28, 38, 255), (221, 228, 232, 255), (158, 169, 182, 255), (27, 28, 38, 255), (27, 28, 38, 255)],
    ],
    dtype=np.uint8,
)

# Exact 9x5 pixel-for-pixel RGBA table of user-refined slender dark trousers & shoes (raw x=17..25, y=34..38)
USER_PANTS_RGBA: Final[np.ndarray] = np.array(
    [
        [(27, 28, 38, 255), (0, 0, 8, 255), (38, 40, 50, 255), (57, 47, 61, 255), (51, 46, 40, 255), (0, 0, 0, 255), (2, 2, 0, 255), (0, 10, 21, 255), (27, 28, 38, 255)],
        [(27, 28, 38, 255), (0, 0, 11, 255), (50, 53, 64, 255), (53, 35, 73, 255), (52, 46, 36, 255), (9, 3, 0, 255), (38, 40, 50, 255), (50, 53, 64, 255), (27, 28, 38, 255)],
        [(27, 28, 38, 255), (2, 0, 3, 255), (62, 41, 59, 255), (63, 47, 48, 255), (62, 50, 50, 255), (5, 0, 0, 255), (20, 0, 0, 255), (61, 64, 76, 255), (27, 28, 38, 255)],
        [(40, 44, 46, 255), (0, 0, 2, 255), (44, 47, 49, 255), (11, 10, 12, 255), (16, 8, 10, 255), (10, 1, 0, 255), (71, 59, 59, 255), (59, 49, 49, 255), (39, 43, 56, 255)],
        [(34, 39, 45, 255), (3, 8, 14, 255), (36, 41, 47, 255), (0, 0, 0, 0), (0, 0, 0, 0), (17, 14, 20, 255), (13, 10, 16, 255), (58, 61, 72, 255), (0, 0, 0, 0)],
    ],
    dtype=np.uint8,
)

# Matching slender 9px jumping trousers (exact same charcoal-plum palette as USER_PANTS_RGBA)
PANTS_JUMP_ROWS: Final[tuple[str, ...]] = (
    "OzdpkzzkO",
    "OzkpO.zkO",
    "OzdO..dsO",
    "OOO...OOO",
)

# Matching seated-on-floor trousers (adapted from 角色10-4/skill/frame_10 in user's charcoal-plum palette)
PANTS_SITTING_ROWS: Final[tuple[str, ...]] = (
    "..OzdpkzkdO..",
    ".OzdkpOzkdKO.",
    "OOzdO...OdsOO",
    "OOOO.....OOOO",
)


# ---------------------------------------------------------------------------
# Core Pixel-Grid Snapping & Color Utilities
# ---------------------------------------------------------------------------
def snap_native(path: Path, ox: float = 2.0, oy: float = 2.0, pitch: float = NATIVE_PITCH) -> np.ndarray:
    """Snap an extracted video frame cleanly onto its 1:1 native pixel grid."""
    with Image.open(path) as img:
        arr = np.array(img.convert("RGBA"))
    h_in, w_in = arr.shape[:2]
    xs = np.round(np.arange(ox, w_in - 0.5, pitch)).astype(int)
    ys = np.round(np.arange(oy, h_in - 0.5, pitch)).astype(int)
    samples = [
        arr[np.ix_(np.clip(ys + dy, 0, h_in - 1), np.clip(xs + dx, 0, w_in - 1))]
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
    ]
    st = np.stack(samples, axis=0)
    op = st[:, :, :, 3] > 127
    mask = op.sum(axis=0) >= 5
    rgb_f = st[:, :, :, :3].astype(np.float32)
    rgb_f[~op] = np.nan
    out = np.zeros((len(ys), len(xs), 4), dtype=np.uint8)
    if np.any(mask):
        med = np.nanmedian(rgb_f[:, mask, :], axis=0)
        out[mask, :3] = np.round(med).astype(np.uint8)
        out[mask, 3] = 255
    return out


def snap_cropped(path: Path, pitch: float, ox: float, oy: float) -> np.ndarray:
    """Snap a sprite at custom pitch/origin and return its tight non-empty crop."""
    snapped = snap_native(path, ox=ox, oy=oy, pitch=pitch)
    ys, xs = np.where(snapped[:, :, 3] > 0)
    return snapped[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0..255] -> HSV (H in [0..360), S/V in [0..1])."""
    rf = rgb[:, :, 0].astype(np.float32) / 255.0
    gf = rgb[:, :, 1].astype(np.float32) / 255.0
    bf = rgb[:, :, 2].astype(np.float32) / 255.0
    mx = np.maximum(np.maximum(rf, gf), bf)
    mn = np.minimum(np.minimum(rf, gf), bf)
    diff = mx - mn
    hue = np.zeros_like(mx)
    nz = diff > 1e-6
    m_r = nz & (mx == rf)
    m_g = nz & (mx == gf) & ~m_r
    m_b = nz & ~m_r & ~m_g
    hue[m_r] = 60.0 * (((gf[m_r] - bf[m_r]) / diff[m_r]) % 6.0)
    hue[m_g] = 60.0 * (((bf[m_g] - rf[m_g]) / diff[m_g]) + 2.0)
    hue[m_b] = 60.0 * (((rf[m_b] - gf[m_b]) / diff[m_b]) + 4.0)
    sat = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)
    return hue, sat, mx


def get_components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Return 8-connected components of a boolean mask."""
    height, width = mask.shape
    visited = np.zeros((height, width), dtype=bool)
    comps: list[list[tuple[int, int]]] = []
    for y in range(height):
        for x in range(width):
            if mask[y, x] and not visited[y, x]:
                queue = deque([(y, x)])
                visited[y, x] = True
                pts: list[tuple[int, int]] = []
                while queue:
                    cy, cx = queue.popleft()
                    pts.append((cy, cx))
                    for ny in range(max(0, cy - 1), min(height, cy + 2)):
                        for nx in range(max(0, cx - 1), min(width, cx + 2)):
                            if mask[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                queue.append((ny, nx))
                comps.append(pts)
    return comps


def keep_large_components(img: np.ndarray, min_area: int = 50) -> np.ndarray:
    """Keep only connected opaque components with area >= `min_area`."""
    out = img.copy()
    height, width = out.shape[:2]
    comps = get_components(out[:, :, 3] > 0)
    keep = np.zeros((height, width), dtype=bool)
    for pts in comps:
        if len(pts) >= min_area:
            for y, x in pts:
                keep[y, x] = True
    out[~keep] = 0
    return out


def blit_rgba(dst: np.ndarray, src: np.ndarray, x0: int, y0: int) -> None:
    """Alpha-composite binary-alpha `src` onto `dst` at `(x0, y0)`."""
    sh, sw = src.shape[:2]
    dh, dw = dst.shape[:2]
    for y in range(sh):
        dy = y0 + y
        if 0 <= dy < dh:
            for x in range(sw):
                dx = x0 + x
                if 0 <= dx < dw and src[y, x, 3] > 127:
                    dst[dy, dx] = src[y, x]


def draw_ascii(
    canvas: np.ndarray,
    rows: Sequence[str],
    pal: dict[str, tuple[int, int, int, int]],
    x0: int,
    y0: int,
) -> None:
    """Draw a pixel-art ASCII template onto `canvas` using `pal`."""
    dh, dw = canvas.shape[:2]
    for dy, row in enumerate(rows):
        py = y0 + dy
        if not (0 <= py < dh):
            continue
        for dx, ch in enumerate(row):
            if ch in pal:
                px = x0 + dx
                if 0 <= px < dw:
                    canvas[py, px] = pal[ch]


def place_on_canvas(sprite: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Place a native RGBA sprite onto the uniform 72x72 transparent canvas."""
    canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    blit_rgba(canvas, sprite, dx, dy)
    return canvas


# ---------------------------------------------------------------------------
# Character Customization Pipeline (Black Hair + 16-2 Glasses + 9-1 White Shirt)
# ---------------------------------------------------------------------------
def clean_skill_debris(img: np.ndarray, idx: int) -> np.ndarray:
    """Remove foreign neighbor-bleed debris from extracted 角色9-3 skill frames."""
    out = keep_large_components(img, min_area=50)
    height, width = out.shape[:2]
    yy, xx = np.indices((height, width))

    if idx == 40:
        hue, sat, _ = rgb_to_hsv(out[:, :, :3])
        r = out[:, :, 0].astype(int)
        g = out[:, :, 1].astype(int)
        red_petal = (out[:, :, 3] > 0) & ((hue < 22) | (hue > 338)) & (sat > 0.35) & (r > g + 30)
        red_petal &= (xx < 24) | (yy < 65)
        out[red_petal] = 0
        out[:60, :24] = 0
        out[64:75, :9] = 0
        out = keep_large_components(out, min_area=50)
    elif idx == 56:
        out[98:, :] = 0
        out[97:, :22] = 0
        out[69:71, 11:14] = 0
        out = keep_large_components(out, min_area=50)
    elif idx == 57:
        out[100:, :] = 0
        out[99:, :26] = 0
        out = keep_large_components(out, min_area=50)
    elif idx == 44:
        out[102:, :] = 0
        out = keep_large_components(out, min_area=50)
    return out


def build_spotlight_beam_mask(img: np.ndarray) -> np.ndarray:
    """Identify drone and colorful spotlight beam pixels to strip cleanly."""
    height, width = img.shape[:2]
    alpha = img[:, :, 3] > 0
    hue, sat, val = rgb_to_hsv(img[:, :, :3])
    yy, xx = np.indices((height, width))

    drone_zone = alpha & (yy <= 52)
    yellow_beam = alpha & (hue >= 48.0) & (hue <= 72.0) & (sat >= 0.44) & (val >= 0.65)
    purple_beam = alpha & (hue >= 215.0) & (hue <= 335.0) & (sat >= 0.25) & (val >= 0.35)
    eye_zone = (yy >= 68) & (yy <= 86) & (xx >= 19) & (xx <= 42) & (hue < 225.0) & (val > 0.72)
    purple_beam &= ~eye_zone
    return drone_zone | yellow_beam | purple_beam


def extract_character_without_spotlight(skill_raw: np.ndarray, idx: int) -> np.ndarray:
    """Isolate 角色9-3 cleanly from a skill frame by stripping the spotlight cone and drone."""
    cleaned = clean_skill_debris(skill_raw, idx)
    beam_and_drone = build_spotlight_beam_mask(cleaned)
    out = cleaned.copy()
    out[beam_and_drone] = 0
    height, width = out.shape[:2]
    hue, sat, _ = rgb_to_hsv(out[:, :, :3])
    for _ in range(2):
        alpha = out[:, :, 3] > 0
        padded = np.pad(alpha, 1, mode="constant")
        is_border = alpha & ~(
            padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
        )
        fringe = is_border & (
            ((hue >= 46) & (hue <= 78) & (sat >= 0.35))
            | ((hue >= 210) & (hue <= 338) & (sat >= 0.22))
        )
        out[fringe] = 0
    comps = get_components(out[:, :, 3] > 0)
    if comps:
        comps.sort(key=len, reverse=True)
        keep = np.zeros((height, width), dtype=bool)
        for y, x in comps[0]:
            keep[y, x] = True
        out[~keep] = 0
    return out


def _map_lum_to_black_hair(lum_val: float) -> tuple[int, int, int]:
    """Map blonde/tan hair luminance to a crisp 5-tier glossy obsidian-black ramp."""
    if lum_val >= 224.0:
        return (74, 78, 98)
    if lum_val >= 200.0:
        return (52, 55, 70)
    if lum_val >= 174.0:
        return (38, 40, 52)
    if lum_val >= 134.0:
        return (27, 28, 38)
    return (18, 18, 25)


def recolor_hair_black(
    img: np.ndarray,
    torso_box: tuple[int, int, int, int] | None = None,
    face_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Recolor all of 角色9-3's blonde/tan hair to sleek multi-tone black."""
    out = img.copy()
    height, width = out.shape[:2]
    alpha = out[:, :, 3] > 0
    rgb = out[:, :, :3]
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    hue, sat, val = rgb_to_hsv(rgb)
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    prot = np.zeros((height, width), dtype=bool)
    prot |= alpha & (g > r + 10) & (g > b + 15)
    prot |= alpha & (b > r + 15) & (b > 155)
    prot |= alpha & ((hue < 15.0) | (hue > 335.0)) & (sat > 0.30)

    if torso_box is not None:
        tx0, ty0, tx1, ty1 = torso_box
        prot[max(0, ty0) : min(height, ty1), max(0, tx0) : min(width, tx1)] = True

    hair = (
        alpha
        & ~prot
        & (hue >= 17.0) & (hue <= 52.0)
        & (sat >= 0.19) & (sat <= 0.58)
        & (val >= 0.22) & (val <= 0.99)
        & ((g - b) >= 13)
        & ((r - b) >= 28)
    )

    if face_box is not None:
        fx0, fy0, fx1, fy1 = face_box
        in_face = np.zeros((height, width), dtype=bool)
        in_face[max(0, fy0) : min(height, fy1), max(0, fx0) : min(width, fx1)] = True
        skin_in_face = in_face & (
            ((sat < 0.24) & (val > 0.72))
            | ((hue < 25.0) & (val > 0.65))
            | ((g - b) < 24)
        )
        hair &= ~skin_in_face
        prot |= skin_in_face

    candidate_speck = (
        alpha
        & ~prot
        & (hue >= 14.0) & (hue <= 72.0)
        & (sat >= 0.11) & (sat <= 0.65)
        & (val >= 0.20)
        & ((r - b) >= 10)
        & ((g - b) >= 7)
    )
    for _ in range(3):
        padded = np.pad(hair.astype(np.int32), 1, mode="constant")
        nbrs = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
            + padded[1:-1, :-2] + padded[1:-1, 2:]
            + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        )
        hair |= candidate_speck & (nbrs >= 2)

    dark_outline = alpha & (lum < 65)
    padded_h = np.pad(hair.astype(np.int32), 1, mode="constant")
    padded_o = np.pad(dark_outline.astype(np.int32), 1, mode="constant")
    nbr_h = (
        padded_h[:-2, :-2] + padded_h[:-2, 1:-1] + padded_h[:-2, 2:]
        + padded_h[1:-1, :-2] + padded_h[1:-1, 2:]
        + padded_h[2:, :-2] + padded_h[2:, 1:-1] + padded_h[2:, 2:]
    )
    nbr_o = (
        padded_o[:-2, :-2] + padded_o[:-2, 1:-1] + padded_o[:-2, 2:]
        + padded_o[1:-1, :-2] + padded_o[1:-1, 2:]
        + padded_o[2:, :-2] + padded_o[2:, 1:-1] + padded_o[2:, 2:]
    )
    hair |= candidate_speck & (nbr_h >= 1) & ((nbr_h + nbr_o) >= 3)

    ys, xs = np.where(hair)
    for y, x in zip(ys, xs):
        out[y, x, :3] = _map_lum_to_black_hair(float(lum[y, x]))

    if face_box is not None:
        fx0, fy0, fx1, fy1 = face_box
        for y in range(max(0, fy0 - 2), min(height, fy0 + 3)):
            for x in range(max(0, fx0), min(width, fx1)):
                if out[y, x, 3] == 0 or hair[y, x]:
                    continue
                if hue[y, x] < 20.0 and sat[y, x] > 0.25 and val[y, x] > 0.65:
                    out[y, x, :3] = SKIN_FOREHEAD_SHADOW

    return out


def apply_162_glasses(img: np.ndarray, lx0: int, gy0: int) -> np.ndarray:
    """Erase 9-3's half-rim glasses and apply 16-2's lensless black octagonal frame."""
    out = img.copy()
    height, width = out.shape[:2]

    for y in range(max(0, gy0 + 1), min(height, gy0 + 6)):
        for x in range(max(0, lx0 - 1), min(width, lx0 + 15)):
            if out[y, x, 3] == 0:
                continue
            r, g, b = [int(c) for c in out[y, x, :3]]
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            sat = (max(r, g, b) - min(r, g, b)) / max(1, max(r, g, b))
            if 58 <= lum <= 185 and sat <= 0.26 and (lx0 <= x <= lx0 + 14):
                out[y, x, :3] = SKIN_MAIN
            if y == gy0 + 4 and b > r + 8 and lum > 165 and (lx0 + 1 <= x <= lx0 + 13):
                out[y, x, :3] = SKIN_BLUSH

    for dx, dy in ((2, 4), (3, 4), (11, 4), (12, 4)):
        px, py = lx0 + dx, gy0 + dy
        if 0 <= px < width and 0 <= py < height and out[py, px, 3] > 0:
            r, g, _ = [int(c) for c in out[py, px, :3]]
            if r > 180 and g > 150:
                out[py, px, :3] = SKIN_BLUSH

    for dx, dy in GLASSES_162_COORDS:
        px, py = lx0 + dx, gy0 + dy
        if 0 <= px < width and 0 <= py < height:
            out[py, px, :3] = FRAME_BLACK
            out[py, px, 3] = 255

    return out


def apply_white_shirt_standing(gl_img: np.ndarray, ey: int, feet_y: int = 38) -> np.ndarray:
    """Apply user-refined white shirt & slender dark trousers cleanly (coat tails removed).

    On `idle/frame_00` (`ey=20`), this reproduces the user-uploaded sprite 100% pixel-for-pixel.
    """
    out = gl_img.copy()
    h, w = out.shape[:2]

    # Step 1: Cleanly erase 9-3's flaring trench-coat tails below y=33 while preserving her
    # exact black hair curve on the far left (x<=14, y<=35) and right side-lock (x>=26, y<=33).
    for y in range(34, min(h, feet_y + 1)):
        # Left coat tail region (keep black hair at y=34 x<=14 and y=35 x=10..11)
        for x in range(8, 17):
            if y == 34 and x <= 14:
                continue
            if y == 35 and x in (10, 11):
                continue
            out[y, x] = 0
        # Right coat tail region (all pixels right of right pant leg x>=26 at y>=34)
        for x in range(26, min(w, 33)):
            out[y, x] = 0

    # Step 2: Anchor the user's exact 12x6 white shirt right under her chin (`ey+8 .. ey+13`)
    shirt_x0 = 15
    shirt_y0 = ey + 8  # y=28 when ey=20 (exact match with user's y=56 on 72x72 canvas!)
    pants_x0 = 17
    pants_y0 = feet_y - 4  # y=34..38 (exact match with user's y=62..66 on 72x72 canvas!)

    # Collar highlight pixel immediately above shirt (x=18, y=ey+7 -> canvas (28,55))
    if 0 <= shirt_y0 - 1 < h and 0 <= shirt_x0 + 3 < w:
        out[shirt_y0 - 1, shirt_x0 + 3] = (236, 242, 239, 255)

    # Stamp top 5 rows of user's exact white shirt anchored to chin
    for dy in range(5):
        py = shirt_y0 + dy
        if 0 <= py < h:
            out[py, shirt_x0 : shirt_x0 + 12] = USER_SHIRT_RGBA[dy]

    # When breathing lifts her head (ey=18 or 19), seamlessly fill the 1-2px gap above hem
    # with row 4 of the user's shirt so there is zero break between shirt & trousers!
    for py in range(shirt_y0 + 5, pants_y0 - 1):
        if 0 <= py < h:
            out[py, shirt_x0 : shirt_x0 + 12] = USER_SHIRT_RGBA[4]

    # Always place the user's distinctive split-hem shadow row directly above trousers (y=pants_y0-1)
    if 0 <= pants_y0 - 1 < h:
        out[pants_y0 - 1, shirt_x0 : shirt_x0 + 12] = USER_SHIRT_RGBA[5]

    # Step 3: Stamp user's exact 9x5 slender dark trousers & shoes (preserving transparent gap between shoes)
    for dy in range(5):
        py = pants_y0 + dy
        if 0 <= py < h:
            out[py, pants_x0 : pants_x0 + 9] = USER_PANTS_RGBA[dy]

    return out


def apply_white_shirt_to_skill_pose(gl_img: np.ndarray, lx0: int, gy0: int, is_jump: bool) -> np.ndarray:
    """Apply user-refined white shirt & matching slender dark trousers onto jump/happy poses."""
    out = gl_img.copy()
    h, w = out.shape[:2]
    shirt_x0 = lx0        # exact same horizontal alignment as idle (lx0=15 -> shirt_x0=15)
    shirt_y0 = gy0 + 9    # exact same vertical offset under chin as idle (gy0=19 -> shirt_y0=28)
    pants_x0 = shirt_x0 + 2
    pants_y0 = shirt_y0 + 6

    # Clear old torso, gold coat buttons & flaring grey skirt/boot remnants cleanly
    clear_h = 16 if is_jump else 14
    for y in range(shirt_y0, min(h, shirt_y0 + clear_h)):
        for x in range(max(0, shirt_x0), min(w, shirt_x0 + 12)):
            out[y, x] = 0
    if is_jump:
        for y in range(pants_y0 + 4, min(h, pants_y0 + 14)):
            for x in range(max(0, shirt_x0 - 4), min(w, shirt_x0 + 20)):
                out[y, x] = 0
        for y in range(pants_y0, min(h, pants_y0 + 5)):
            for x in range(max(0, shirt_x0 + 12), min(w, shirt_x0 + 18)):
                if out[y, x, 3] == 0:
                    continue
                r, g, b = [int(c) for c in out[y, x, :3]]
                if r > b + 6 or (r > 80 and g > 80 and b > 80):
                    out[y, x] = 0
    else:
        for y in range(pants_y0, min(h, pants_y0 + 9)):
            for x in range(max(0, shirt_x0 - 3), min(w, shirt_x0 + 15)):
                if out[y, x, 3] == 0:
                    continue
                r, g, b = [int(c) for c in out[y, x, :3]]
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                sat = (max(r, g, b) - min(r, g, b)) / max(1, max(r, g, b))
                if 70 <= lum <= 220 and sat <= 0.22:
                    out[y, x] = 0

    # Stamp collar highlight pixel + user's exact 12x6 painterly white shirt
    if 0 <= shirt_y0 - 1 < h and 0 <= shirt_x0 + 3 < w:
        out[shirt_y0 - 1, shirt_x0 + 3] = (236, 242, 239, 255)
    for dy in range(6):
        py = shirt_y0 + dy
        if 0 <= py < h:
            for dx in range(12):
                px = shirt_x0 + dx
                if 0 <= px < w:
                    out[py, px] = USER_SHIRT_RGBA[dy, dx]

    if is_jump:
        draw_ascii(out, PANTS_JUMP_ROWS, OUTFIT_PAL, pants_x0, pants_y0)
    else:
        for dy in range(5):
            py = pants_y0 + dy
            if 0 <= py < h:
                for dx in range(9):
                    px = pants_x0 + dx
                    if 0 <= px < w:
                        out[py, px] = USER_PANTS_RGBA[dy, dx]
    return out


# ---------------------------------------------------------------------------
# Facial Expression Modifiers (strictly inside 16-2 lensless black frames)
# ---------------------------------------------------------------------------
def set_expression(canvas: np.ndarray, lx0: int, gy0: int, expr: str) -> None:
    """Apply crisp native-pixel facial expressions cleanly inside the open 16-2 glasses."""
    h, w = canvas.shape[:2]

    if expr == "glint":
        for dx, dy in ((2, 1), (1, 2), (11, 1), (10, 2)):
            px, py = lx0 + dx, gy0 + dy
            if 0 <= px < w and 0 <= py < h:
                canvas[py, px] = (255, 255, 255, 255)
        return

    left_inner = [
        (lx0 + dx, gy0 + dy)
        for dy in range(1, 6)
        for dx in range(1, 6)
        if not (dy in (1, 5) and dx in (1, 5))
    ]
    right_inner = [
        (lx0 + dx, gy0 + dy)
        for dy in range(1, 6)
        for dx in range(10, 14)
        if not (dy in (1, 5) and dx in (10, 13))
    ]
    for px, py in left_inner + right_inner:
        if 0 <= px < w and 0 <= py < h:
            canvas[py, px, :3] = SKIN_MAIN
            canvas[py, px, 3] = 255
    for dx in (2, 3, 4, 11, 12):
        px, py = lx0 + dx, gy0 + 4
        if 0 <= px < w and 0 <= py < h:
            canvas[py, px, :3] = SKIN_BLUSH

    for my in range(gy0 + 5, gy0 + 8):
        for mx in range(lx0 + 6, lx0 + 10):
            if 0 <= mx < w and 0 <= my < h and canvas[my, mx, 3] > 0:
                r, g, _ = [int(c) for c in canvas[my, mx, :3]]
                if r > 120 and g < 130:
                    canvas[my, mx, :3] = SKIN_MAIN

    dark = (28, 22, 36, 255)
    mouth_red = (192, 74, 86, 255)
    mouth_soft = (196, 112, 118, 255)
    white = (255, 255, 255, 255)
    blue = (96, 176, 248, 255)

    if expr == "sleep":
        for dx, dy in ((1, 2), (2, 3), (3, 3), (4, 3), (5, 2), (10, 2), (11, 3), (12, 3), (13, 2)):
            canvas[gy0 + dy, lx0 + dx] = dark
        canvas[gy0 + 6, lx0 + 7] = mouth_soft
        canvas[gy0 + 6, lx0 + 8] = mouth_soft
    elif expr == "squint":
        for dx, dy in ((2, 1), (3, 2), (4, 2), (2, 3), (12, 1), (11, 2), (10, 2), (12, 3)):
            canvas[gy0 + dy, lx0 + dx] = dark
        for dx, dy in ((7, 5), (8, 5), (7, 6), (8, 6)):
            canvas[gy0 + dy, lx0 + dx] = mouth_red
    elif expr == "happy":
        for dx, dy in ((1, 3), (2, 2), (3, 2), (4, 2), (5, 3), (10, 3), (11, 2), (12, 2), (13, 3)):
            canvas[gy0 + dy, lx0 + dx] = dark
        for dx, dy in ((7, 5), (8, 5), (7, 6), (8, 6)):
            canvas[gy0 + dy, lx0 + dx] = mouth_red
    elif expr == "dizzy":
        for dx, dy in ((2, 1), (4, 1), (3, 2), (2, 3), (4, 3), (10, 1), (12, 1), (11, 2), (10, 3), (12, 3)):
            canvas[gy0 + dy, lx0 + dx] = dark
        for dx, dy in ((6, 6), (7, 5), (8, 6), (9, 5)):
            canvas[gy0 + dy, lx0 + dx] = mouth_soft
    elif expr == "reading":
        for dx, dy in ((2, 2), (3, 2), (4, 2), (10, 2), (11, 2), (12, 2)):
            canvas[gy0 + dy, lx0 + dx] = white
        for dx, dy in ((3, 3), (4, 3), (11, 3), (12, 3)):
            canvas[gy0 + dy, lx0 + dx] = blue
        for dx, dy in ((2, 1), (3, 1), (4, 1), (10, 1), (11, 1), (12, 1)):
            canvas[gy0 + dy, lx0 + dx] = dark
        canvas[gy0 + 6, lx0 + 7] = mouth_soft
        canvas[gy0 + 6, lx0 + 8] = mouth_soft
    elif expr == "reading_left":
        for dx, dy in ((2, 2), (3, 2), (4, 2), (10, 2), (11, 2), (12, 2)):
            canvas[gy0 + dy, lx0 + dx] = white
        for dx, dy in ((2, 3), (3, 3), (10, 3), (11, 3)):
            canvas[gy0 + dy, lx0 + dx] = blue
        for dx, dy in ((2, 1), (3, 1), (4, 1), (10, 1), (11, 1), (12, 1)):
            canvas[gy0 + dy, lx0 + dx] = dark
        canvas[gy0 + 6, lx0 + 7] = mouth_soft
        canvas[gy0 + 6, lx0 + 8] = mouth_soft
    elif expr == "shock":
        for dx, dy in (
            (2, 1), (3, 1), (4, 1), (2, 2), (3, 2), (4, 2), (2, 3), (3, 3), (4, 3),
            (10, 1), (11, 1), (12, 1), (10, 2), (11, 2), (12, 2), (10, 3), (11, 3), (12, 3),
        ):
            canvas[gy0 + dy, lx0 + dx] = white
        canvas[gy0 + 2, lx0 + 3] = dark
        canvas[gy0 + 2, lx0 + 11] = dark
        for dx, dy in ((7, 5), (8, 5), (7, 6), (8, 6)):
            canvas[gy0 + dy, lx0 + dx] = mouth_red

    for dx, dy in GLASSES_162_COORDS:
        px, py = lx0 + dx, gy0 + dy
        if 0 <= px < w and 0 <= py < h:
            canvas[py, px, :3] = FRAME_BLACK
            canvas[py, px, 3] = 255


# ---------------------------------------------------------------------------
# Extracted Native Props from `asset/`
# ---------------------------------------------------------------------------
def draw_wooden_bow(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    pose: str = "rest",
) -> None:
    """Draw a crisp native-pixel curved wooden bow (`rest`, `half`, `full`, `release`)."""
    pal = {
        "#": (27, 28, 38, 255),      # crisp ink outline matching character linework
        "H": (228, 172, 98, 255),    # sunlit honey-oak highlight
        "M": (176, 114, 54, 255),    # warm oak midtone
        "D": (118, 68, 30, 255),     # rich walnut shadow
        "G": (236, 196, 86, 255),    # subtle brass grip wrap
        "L": (86, 48, 30, 255),      # leather bow grip
        "S": (222, 208, 182, 255),   # crisp warm linen bowstring (readable on light & dark desktop)
        "s": (146, 134, 114, 255),   # darker taut string shadow accent
        "P": (246, 224, 208, 255),   # skin hand holding grip/string
    }
    if pose == "rest":
        rows = (
            ".....###......",
            "....#HM##.....",
            "....#S#HM#....",
            ".....S.#HM#...",
            ".....S..#MD#..",
            ".....S...#MD#.",
            ".....S...#HM#.",
            ".....S....#GL#",
            ".....S....#PL#",
            ".....S....#GL#",
            ".....S...#HM#.",
            ".....S...#MD#.",
            ".....S..#MD#..",
            ".....S.#MD#...",
            "....#S#MD#....",
            "....#DM##.....",
            ".....###......",
        )
        draw_ascii(canvas, rows, pal, x0, y0)
    elif pose == "half":
        rows = (
            "....###.......",
            "...#HM##......",
            "...#S#HM#.....",
            "...S..#HM#....",
            "..S....#MD#...",
            "..S.....#MD#..",
            ".S......#HM#..",
            ".S.......#GL#.",
            "PS.......#PL#.",
            ".S.......#GL#.",
            ".S......#HM#..",
            "..S.....#MD#..",
            "..S....#MD#...",
            "...S..#MD#....",
            "...#S#MD#.....",
            "...#DM##......",
            "....###.......",
        )
        draw_ascii(canvas, rows, pal, x0, y0)
    elif pose == "full":
        rows = (
            "....###.......",
            "...#HM##......",
            "..#S##HM#.....",
            "..S...#HM#....",
            ".S.....#MD#...",
            ".S......#MD#..",
            "S.......#HM#..",
            "S........#GL#.",
            "P........#PL#.",
            "S........#GL#.",
            "S.......#HM#..",
            ".S......#MD#..",
            ".S.....#MD#...",
            "..S...#MD#....",
            "..#S##MD#.....",
            "...#DM##......",
            "....###.......",
        )
        draw_ascii(canvas, rows, pal, x0, y0)
    elif pose == "release":
        rows = (
            ".....###......",
            "....#HM##.....",
            ".....##HM#....",
            "......S#HM#...",
            ".......S#MD#..",
            ".......S.#MD#.",
            ".......S.#HM#.",
            ".......s..#GL#",
            ".......s..#PL#",
            ".......s..#GL#",
            ".......S.#HM#.",
            ".......S.#MD#.",
            ".......S#MD#..",
            "......S#MD#...",
            ".....##MD#....",
            "....#DM##.....",
            ".....###......",
        )
        draw_ascii(canvas, rows, pal, x0, y0)


def draw_wooden_arrow(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    length: int = 13,
    *,
    with_trail: bool = False,
) -> None:
    """Draw a horizontal wooden arrow with red-white fletching and steel arrowhead."""
    h, w = canvas.shape[:2]
    outline = (27, 28, 38, 255)
    shaft_hi = (218, 160, 92, 255)
    shaft_sh = (138, 84, 38, 255)
    fletch_w = (252, 252, 255, 255)
    fletch_r = (234, 82, 98, 255)
    tip_hi = (236, 244, 255, 255)
    tip_mid = (156, 174, 198, 255)

    if with_trail:
        for tx in range(max(2, x0 - 10), x0):
            if 2 <= tx < w - 2 and 2 <= y0 < h - 2:
                canvas[y0, tx] = (255, 255, 255, 255)
                if tx >= x0 - 7:
                    canvas[y0 - 1, tx] = (154, 234, 255, 255)
                    canvas[y0 + 1, tx] = (255, 224, 108, 255)

    # Fletching feathers at tail (x0 .. x0+2)
    for dx, dy, col in (
        (0, -1, fletch_r), (1, -1, fletch_w), (2, -1, fletch_w),
        (0, 1, fletch_r), (1, 1, fletch_w), (2, 1, fletch_w),
    ):
        px, py = x0 + dx, y0 + dy
        if 2 <= px < w - 2 and 2 <= py < h - 2:
            canvas[py, px] = col

    # Wooden shaft (x0 .. x0+length-3)
    for dx in range(0, max(3, length - 2)):
        px = x0 + dx
        if 2 <= px < w - 2 and 2 <= y0 < h - 2:
            canvas[y0, px] = shaft_hi
            if y0 + 1 < h - 2 and dx >= 3:
                canvas[y0 + 1, px] = shaft_sh

    # Steel arrowhead at front (x0+length-3 .. x0+length)
    tip_x = x0 + length - 2
    for dx, dy, col in (
        (-1, -1, outline), (0, -1, tip_mid), (1, -1, outline),
        (-1, 0, tip_mid), (0, 0, tip_hi), (1, 0, tip_hi), (2, 0, outline),
        (-1, 1, outline), (0, 1, tip_mid), (1, 1, outline),
    ):
        px, py = tip_x + dx, y0 + dy
        if 2 <= px < w - 2 and 2 <= py < h - 2:
            canvas[py, px] = col


def draw_archery_target(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    *,
    recoil_x: int = 0,
    arrow_embedded: bool = False,
    arrow_wobble: int = 0,
) -> None:
    """Draw a 3/4-perspective straw archery target on a wooden stand, with optional bullseye arrow."""
    pal = {
        "#": (27, 28, 38, 255),      # crisp ink outline
        "W": (248, 250, 255, 255),   # outer white target ring
        "R": (228, 56, 74, 255),     # vivid red target ring
        "Y": (255, 218, 68, 255),    # golden bullseye center
        "S": (218, 174, 96, 255),    # golden straw target rim
        "s": (156, 112, 54, 255),    # shaded straw side
        "M": (166, 108, 56, 255),    # wooden tripod leg mid
        "D": (112, 66, 32, 255),     # wooden tripod leg shadow
    }
    # 12w x 21h target centered with bullseye at local (4, 9) -> global (cx + recoil_x, cy)
    rows = (
        "....###.....",
        "....#M#.....",
        "...#####....",
        "..#WW#SS#...",
        ".#WRRW#SS#..",
        ".#WRWR#sS#..",
        "#WRWRRW#sS#.",
        "#WRWYYW#sS#.",
        "#WRWYYW#sS#.",
        "#WRWYYW#sS#.",
        "#WRWRRW#sS#.",
        ".#WRWR#sS#..",
        ".#WRRW#SS#..",
        "..#WW#SS#...",
        "...#####....",
        "..#M#.#D#...",
        "..#M#..#D#..",
        ".#M#...#D#..",
        ".#D#....#D#.",
        ".##......##.",
    )
    tx = cx + recoil_x - 4
    ty = cy - 8
    draw_ascii(canvas, rows, pal, tx, ty)

    if arrow_embedded:
        # Arrow shaft planted firmly into the golden bullseye center `(cx + recoil_x, cy)`
        # Sticking out cleanly to the left with red/white fletching tail
        hit_x = cx + recoil_x
        hit_y = cy
        h, w = canvas.shape[:2]
        outline = (27, 28, 38, 255)
        shaft_hi = (218, 160, 92, 255)
        shaft_sh = (132, 78, 34, 255)
        fletch_w = (252, 252, 255, 255)
        fletch_r = (234, 82, 98, 255)

        tail_x = hit_x - 10
        # Impact shadow pixel right where shaft pierces the bullseye
        if 2 <= hit_x < w - 2 and 2 <= hit_y < h - 2:
            canvas[hit_y, hit_x] = outline
        for i in range(10):
            px = tail_x + i
            # Subtle vibration wobble near tail on impact frame (`arrow_wobble` in {-1, 0, 1})
            py = hit_y + (arrow_wobble if i < 4 else 0)
            if 2 <= px < w - 2 and 2 <= py < h - 2:
                canvas[py, px] = shaft_hi
                if py + 1 < h - 2 and i >= 3:
                    canvas[py + 1, px] = shaft_sh
        # Red-white fletching feathers at tail end
        fy = hit_y + arrow_wobble
        for dx, dy, col in (
            (0, -1, fletch_r), (1, -1, fletch_w), (2, -1, fletch_w),
            (0, 1, fletch_r), (1, 1, fletch_w), (2, 1, fletch_w),
        ):
            px, py = tail_x + dx, fy + dy
            if 2 <= px < w - 2 and 2 <= py < h - 2:
                canvas[py, px] = col


def build_pixel_bicycle(spoke_phase: int = 0) -> np.ndarray:
    """Build a crisp native-pixel city bicycle (thin spoked wheels, mint frame, basket)."""
    w, h = 42, 29
    bike = np.zeros((h, w, 4), dtype=np.uint8)

    ink = (27, 28, 38, 255)
    tire = (42, 46, 58, 255)
    rim_hi = (224, 232, 242, 255)
    rim_sh = (158, 170, 188, 255)
    spoke = (196, 208, 224, 255)
    hub = (92, 100, 118, 255)
    frame_hi = (118, 222, 206, 255)
    frame_mid = (62, 178, 166, 255)
    frame_sh = (34, 118, 114, 255)
    saddle_hi = (164, 104, 58, 255)
    saddle_sh = (106, 62, 34, 255)
    basket_hi = (224, 176, 108, 255)
    basket_sh = (166, 118, 64, 255)
    chrome = (214, 224, 236, 255)
    bell = (250, 214, 92, 255)

    def put(px: int, py: int, col: tuple[int, int, int, int]) -> None:
        if 0 <= px < w and 0 <= py < h:
            bike[py, px] = col

    def draw_line(
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        col: tuple[int, int, int, int],
        *,
        outline: bool = False,
    ) -> None:
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        pts: list[tuple[int, int]] = []
        for i in range(steps + 1):
            t = i / steps
            pts.append((int(round(x0 + (x1 - x0) * t)), int(round(y0 + (y1 - y0) * t))))
        if outline:
            for px, py in pts:
                for ox, oy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                    nx, ny = px + ox, py + oy
                    if 0 <= nx < w and 0 <= ny < h and bike[ny, nx, 3] == 0:
                        bike[ny, nx] = ink
        for px, py in pts:
            put(px, py, col)

    def draw_wheel(cx: int, cy: int) -> None:
        # Crisp thin bicycle wheel (radius 7): rubber outer tire + silver rim + spinning thin spokes
        for dy in range(-7, 8):
            for dx in range(-7, 8):
                dist = float(np.hypot(dx, dy))
                px, py = cx + dx, cy + dy
                if not (0 <= px < w and 0 <= py < h):
                    continue
                if 6.3 <= dist <= 7.4:
                    bike[py, px] = ink if (dy >= 4 or dist >= 7.0) else tire
                elif 5.2 <= dist < 6.3:
                    bike[py, px] = rim_hi if dy <= 0 else rim_sh
        # Thin rotating silver spokes (transparent gaps between spokes!)
        if spoke_phase % 2 == 0:
            for d in range(-5, 6):
                if abs(d) >= 2:
                    put(cx + d, cy, spoke)
                    put(cx, cy + d, spoke)
            for d in (-3, 3):
                put(cx + d, cy + d, rim_sh)
                put(cx + d, cy - d, rim_sh)
        else:
            for d in range(-4, 5):
                if abs(d) >= 2:
                    put(cx + d, cy + d, spoke)
                    put(cx + d, cy - d, spoke)
            for d in (-4, 4):
                put(cx + d, cy, rim_sh)
                put(cx, cy + d, rim_sh)
        # Hub axle
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if abs(dx) + abs(dy) <= 1:
                    put(cx + dx, cy + dy, rim_hi if (dx == 0 and dy == 0) else hub)

    rear_cx, rear_cy = 8, 21
    front_cx, front_cy = 33, 21
    crank_x, crank_y = 19, 21

    # 1. Both thin spoked wheels
    draw_wheel(rear_cx, rear_cy)
    draw_wheel(front_cx, front_cy)

    # 2. Classic slim step-through / diamond mint-teal bicycle frame
    draw_line(rear_cx, rear_cy, crank_x, crank_y, frame_sh, outline=True)      # chainstay
    draw_line(rear_cx, rear_cy, 15, 11, frame_mid, outline=True)               # seatstay
    draw_line(crank_x, crank_y, 14, 9, frame_hi, outline=True)                 # seat tube
    draw_line(crank_x, crank_y, 28, 10, frame_hi, outline=True)                # down tube
    draw_line(15, 11, 28, 10, frame_mid, outline=True)                         # top tube
    draw_line(28, 9, front_cx, front_cy, frame_hi, outline=True)               # front fork
    # Subtle silver rear luggage rack touch / fender accents over wheel tops
    for dx in (-3, -2, -1, 0, 1, 2):
        put(rear_cx + dx, rear_cy - 8, frame_sh if dx < 0 else frame_mid)
        put(front_cx + dx, front_cy - 8, frame_mid if dx <= 0 else frame_hi)

    # 3. Crankset chainring & moving pedal
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            d2 = dx * dx + dy * dy
            if d2 <= 4:
                put(crank_x + dx, crank_y + dy, ink if d2 >= 3 else chrome)
    put(crank_x, crank_y, hub)
    # Rotating pedal crank arm
    if spoke_phase % 2 == 0:
        draw_line(crank_x, crank_y, crank_x + 2, crank_y + 4, rim_sh)
        for px in range(crank_x + 1, crank_x + 5):
            put(px, crank_y + 4, ink)
    else:
        draw_line(crank_x, crank_y, crank_x - 2, crank_y - 3, rim_sh)
        for px in range(crank_x - 4, crank_x):
            put(px, crank_y - 3, ink)

    # 4. Seat post & warm-brown bicycle saddle
    draw_line(14, 9, 13, 6, chrome, outline=True)
    draw_ascii(
        bike,
        (
            ".######.",
            "#HHSSHH#",
            ".######.",
        ),
        {"#": ink, "H": saddle_hi, "S": saddle_sh},
        9,
        5,
    )

    # 5. Chrome stem, curved city handlebars & golden bike bell
    draw_line(28, 9, 27, 4, chrome, outline=True)
    draw_ascii(
        bike,
        (
            "###B.",
            "#CCC#",
            "..##.",
        ),
        {"#": ink, "C": chrome, "B": bell},
        24,
        2,
    )

    # 6. Cute woven front wicker basket (instantly recognizable city bicycle!)
    draw_ascii(
        bike,
        (
            "#########",
            "#HSHSHSH#",
            "#SHSHSHS#",
            ".#HSHSH#.",
            ".#######.",
        ),
        {"#": ink, "H": basket_hi, "S": basket_sh},
        30,
        5,
    )

    ys, xs = np.where(bike[:, :, 3] > 0)
    return bike[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def build_75_parasol_canopy() -> np.ndarray:
    """Adapt 角色7-5/skill/frame_24's smooth rounded dome contour into a sky-blue & cream parasol."""
    w_c, h_c = 34, 13
    canopy = np.zeros((h_c, w_c, 4), dtype=np.uint8)
    spans = (
        (16, 17),
        (15, 18),
        (10, 23),
        (7, 26),
        (5, 28),
        (3, 30),
        (2, 31),
        (1, 32),
        (1, 32),
        (0, 33),
        (0, 33),
        (0, 33),
    )
    outline = (22, 26, 40, 255)
    sky_hi = (164, 228, 255, 255)
    sky_mid = (104, 192, 245, 255)
    sky_sh = (66, 146, 212, 255)
    cream_hi = (255, 254, 246, 255)
    cream_sh = (224, 232, 244, 255)
    rib_col = (54, 112, 172, 255)
    ferrule = (242, 206, 98, 255)

    for y, (x0, x1) in enumerate(spans):
        for x in range(x0, x1 + 1):
            if y <= 1:
                canopy[y, x] = ferrule if (y == 1 and x in (16, 17)) else outline
                continue
            is_edge = (
                x == x0
                or x == x1
                or y == 2
                or (y > 2 and (x < spans[y - 1][0] or x > spans[y - 1][1]))
            )
            if is_edge or y == 11:
                canopy[y, x] = outline
            else:
                rel = x - 16.5
                panel = int((rel + 17) // 6.8)
                is_rib = (
                    abs(rel) in (5.5, 6.5)
                    or (y >= 4 and x in (11, 22))
                )
                if is_rib and y >= 3:
                    canopy[y, x] = rib_col
                elif panel % 2 == 0:
                    canopy[y, x] = sky_hi if y <= 5 else (sky_mid if y <= 9 else sky_sh)
                else:
                    canopy[y, x] = cream_hi if y <= 8 else cream_sh
    for x in (6, 16, 17, 27):
        canopy[11, x] = (0, 0, 0, 0)
        canopy[10, x] = outline
    return canopy


# ---------------------------------------------------------------------------
# Binary-Alpha Pixel VFX Helpers
# ---------------------------------------------------------------------------
def draw_heart(canvas: np.ndarray, cx: int, cy: int) -> None:
    shape = (".##.##.", "#RR#RR#", "#RRRRR#", ".#RRR#.", "..#R#..", "...#...")
    for dy, row in enumerate(shape):
        for dx, ch in enumerate(row):
            px, py = cx + dx - 3, cy + dy - 3
            if 2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2:
                if ch == "#":
                    canvas[py, px] = (28, 16, 26, 255)
                elif ch == "R":
                    canvas[py, px] = (255, 96, 128, 255)
    if 2 <= cx - 1 < CANVAS_WIDTH - 2 and 2 <= cy - 2 < CANVAS_HEIGHT - 2:
        canvas[cy - 2, cx - 1] = (255, 232, 240, 255)


def draw_sparkle(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    size: int = 2,
    gold_col: tuple[int, int, int, int] = (255, 226, 92, 255),
) -> None:
    core = (255, 252, 228, 255)
    rim = (42, 32, 22, 255)
    pts = [(0, 0)]
    for dist in range(1, size + 1):
        pts.extend([(-dist, 0), (dist, 0), (0, -dist), (0, dist)])
    pset = set(pts)
    for dx, dy in pts:
        for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if (dx + ox, dy + oy) not in pset:
                px, py = cx + dx + ox, cy + dy + oy
                if 2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2:
                    canvas[py, px] = rim
    for dx, dy in pts:
        px, py = cx + dx, cy + dy
        if 2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2:
            canvas[py, px] = core if (dx == 0 and dy == 0) else gold_col


def draw_sun(canvas: np.ndarray, cx: int, cy: int, pulse: int = 0) -> None:
    rim = (126, 62, 16, 255)
    outer = (255, 178, 36, 255)
    inner = (255, 234, 88, 255)
    core = (255, 252, 212, 255)
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            r2 = dx * dx + dy * dy
            px, py = cx + dx, cy + dy
            if not (2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2):
                continue
            if r2 <= 4:
                canvas[py, px] = core
            elif r2 <= 12:
                canvas[py, px] = inner
            elif r2 <= 20:
                canvas[py, px] = outer
            elif r2 <= 26:
                canvas[py, px] = rim
    r_len = 8 + (pulse % 2)
    for vx, vy in ((-1, 0), (0, 1), (-1, 1), (1, 1), (-1, -1)):
        for step in range(6, r_len + 1):
            px, py = cx + vx * step, cy + vy * step
            if 2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2:
                canvas[py, px] = inner if step < r_len else outer


def draw_sweat_drop(canvas: np.ndarray, x0: int, y0: int) -> None:
    draw_ascii(
        canvas,
        (".#.", "#C#", "#B#", ".#."),
        {"#": (24, 42, 78, 255), "C": (205, 242, 255, 255), "B": (108, 198, 255, 255)},
        x0,
        y0,
    )


def draw_dust_puff(canvas: np.ndarray, cx: int, cy: int, radius: int = 3) -> None:
    rim = (68, 74, 92, 255)
    mid = (212, 218, 230, 255)
    hi = (250, 252, 255, 255)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            d2 = dx * dx + dy * dy
            px, py = cx + dx, cy + dy
            if 2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2:
                if d2 <= (radius - 1) ** 2:
                    canvas[py, px] = hi if dy <= 0 else mid
                elif d2 <= radius * radius:
                    canvas[py, px] = rim


def draw_crosshair_81(canvas: np.ndarray, cx: int, cy: int, radius: int = 7, flash: bool = False) -> None:
    """Crimson pixel targeting reticle adapted from 角色8-1/skill/frame_09."""
    red = (255, 236, 240, 255) if flash else (236, 26, 76, 255)
    dark = (140, 18, 52, 255)
    for dist in range(-radius, radius + 1):
        if abs(dist) <= 1:
            continue
        for px, py in ((cx + dist, cy), (cx, cy + dist)):
            if 2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2:
                canvas[py, px] = red
    tick = max(3, radius // 2)
    for sign in (-1, 1):
        for px, py in (
            (cx + sign * tick, cy - 1), (cx + sign * tick, cy + 1),
            (cx - 1, cy + sign * tick), (cx + 1, cy + sign * tick),
        ):
            if 2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2:
                canvas[py, px] = dark
    if 2 <= cx < CANVAS_WIDTH - 2 and 2 <= cy < CANVAS_HEIGHT - 2:
        canvas[cy, cx] = (255, 255, 255, 255)


def draw_open_book(canvas: np.ndarray, x0: int, y0: int, page_turn: int = 0) -> None:
    """Crisp native open pixel book adapted from 角色16-2/f28 gold-trimmed book + 14-4 hold."""
    pal = {
        "#": (20, 24, 38, 255),
        "N": (44, 78, 146, 255),
        "G": (244, 196, 70, 255),
        "W": (255, 253, 244, 255),
        "S": (212, 220, 234, 255),
        "T": (146, 158, 182, 255),
        "P": (246, 224, 208, 255),
    }
    if page_turn == 0:
        rows = (
            ".######.######.",
            "#GWWWW###WWWWG#",
            "#NWTWW#S#WWTWN#",
            "#NWWWW#S#WWWWN#",
            "#PWTWW#S#WWTWP#",
            "#NWWSW#S#WSWWN#",
            "#GNNNN###NNNNG#",
            ".#############.",
        )
        draw_ascii(canvas, rows, pal, x0, y0)
    elif page_turn == 1:
        rows = (
            "..........###..",
            ".######.##WW#..",
            "#GWWWW###WWWS#.",
            "#NWTWW#S#WWTWN#",
            "#NWWWW#S#WWWWN#",
            "#PWTWW#S#WWTWP#",
            "#NWWSW#S#WSWWN#",
            "#GNNNN###NNNNG#",
            ".#############.",
        )
        draw_ascii(canvas, rows, pal, x0, y0 - 1)
    else:
        rows = (
            ".....#####.....",
            "....#WWWWW#....",
            ".####WS#SW####.",
            "#GWWWW#S#WWWWG#",
            "#NWTWW#S#WWTWN#",
            "#PWWWW#S#WWWWP#",
            "#NWWSW#S#WSWWN#",
            "#GNNNN###NNNNG#",
            ".#############.",
        )
        draw_ascii(canvas, rows, pal, x0, y0 - 1)


def draw_thought_dots(canvas: np.ndarray, x0: int, y0: int, n_dots: int) -> None:
    """Crisp `...` concentration bubble adapted from 角色16-1/skill/frame_03."""
    pal = {"#": (24, 28, 42, 255), "W": (255, 255, 255, 255), "D": (66, 78, 108, 255)}
    d1 = "D" if n_dots >= 1 else "W"
    d2 = "D" if n_dots >= 2 else "W"
    d3 = "D" if n_dots >= 3 else "W"
    rows = (
        ".#########.",
        "#WWWWWWWWW#",
        f"#W{d1}WW{d2}WW{d3}W#",
        "#WWWWWWWWW#",
        ".###.#####.",
        "..#........",
    )
    draw_ascii(canvas, rows, pal, x0, y0)


def draw_badminton_racket(canvas: np.ndarray, x0: int, y0: int, pose: str) -> None:
    """Crisp ~1.5x enlarged badminton racket with slim 1px rim & spacious white string mesh."""
    pal = {
        "#": (32, 26, 42, 255),      # crisp ink accents at grip/shaft/throat
        "R": (212, 62, 86, 255),     # slim 1px coral-crimson racket frame
        "D": (146, 36, 56, 255),     # shaded 1px rim for contrast on light/dark desktop
        "H": (252, 134, 152, 255),   # sunlit top highlight along 1px rim
        "W": (250, 253, 255, 255),   # crisp white badminton string bed
        "G": (182, 200, 224, 255),   # subtle string intersection grid
        "M": (166, 178, 200, 255),   # slender metallic shaft
        "B": (58, 66, 92, 255),      # wrapped dark racket grip
    }
    if pose == "ready":
        # 18px tall x 15px wide angled ready pose (slim 1px oval rim + long slender shaft)
        rows = (
            "........HHH....",
            ".......HRRRD...",
            "......RWGWGWD..",
            ".....RWGWGWGWD.",
            ".....RGWGWGWGD.",
            ".....RWGWGWGWD.",
            ".....RGWGWGWGD.",
            ".....RWGWGWGWD.",
            "......RGWGWGD..",
            ".......DRRRD...",
            ".......#MD#....",
            "......#M#......",
            ".....#M#.......",
            "....#M#........",
            "...#M#.........",
            "..#B#..........",
            ".#B#...........",
            ".##............",
        )
        draw_ascii(canvas, rows, pal, x0, y0)
    elif pose == "back":
        # 17px tall backswing pose behind left shoulder (slim 1px rim + angled shaft)
        rows = (
            "..HHH..........",
            ".HRRRD.........",
            "RWGWGWD........",
            "RGWGWGWD.......",
            "RWGWGWGD.......",
            "RGWGWGWD.......",
            "RWGWGWGD.......",
            ".RGWGWD........",
            "..DRRRD........",
            "...#DM#........",
            ".....#M#.......",
            "......#M#......",
            ".......#M#.....",
            "........#M#....",
            ".........#B#...",
            "..........#B#..",
            "...........##..",
        )
        draw_ascii(canvas, rows, pal, x0, y0)
    elif pose == "high":
        # 18px tall overhead jump-contact pose (vertical slim oval + long slender shaft)
        rows = (
            "..HHH....",
            ".HRRRD...",
            "RWGWGWD..",
            "RGWGWGWD.",
            "RWGWGWGD.",
            "RGWGWGWD.",
            "RWGWGWGD.",
            "RGWGWGWD.",
            ".RWGWGD..",
            "..DRRD...",
            "...#M#...",
            "...#M#...",
            "...#M#...",
            "...#M#...",
            "...#M#...",
            "...#B#...",
            "...#B#...",
            "...##....",
        )
        draw_ascii(canvas, rows, pal, x0, y0)
    elif pose == "follow":
        # 16px tall follow-through pose after smash (grip top-left, slim oval down-right)
        rows = (
            "##..............",
            "#B#.............",
            ".#B#............",
            "..#M#...........",
            "...#M#..........",
            "....#M#.........",
            ".....#MD#.......",
            "......DRRRD.....",
            ".....RWGWGWD....",
            "....RWGWGWGWD...",
            "....RGWGWGWGD...",
            "....RWGWGWGWD...",
            "....RGWGWGWGD...",
            ".....RWGWGWD....",
            "......DRRRD.....",
            ".......DDD......",
        )
        draw_ascii(canvas, rows, pal, x0, y0)


def draw_shuttlecock(canvas: np.ndarray, cx: int, cy: int, facing_right: bool = False) -> None:
    """Crisp white feathered shuttlecock with red-tipped cork nose."""
    pal = {
        "#": (22, 24, 38, 255),
        "W": (255, 255, 255, 255),
        "S": (204, 220, 240, 255),
        "C": (228, 70, 82, 255),
    }
    rows = (
        "....###.",
        "..##WW#.",
        ".#WWWWS#",
        "#CWW##..",
        ".###....",
    ) if not facing_right else (
        ".###....",
        ".#WW##..",
        "#SWWWW#.",
        "..##WWC#",
        "....###.",
    )
    draw_ascii(canvas, rows, pal, cx - 4, cy - 2)


def draw_smash_arc_144(canvas: np.ndarray) -> None:
    """Bold Guardian Tales binary-alpha smash crescent arc adapted from 角色14-4/skill/f24,42."""
    rim = (28, 36, 58, 255)
    cyan = (112, 224, 255, 255)
    gold = (255, 232, 102, 255)
    white = (255, 255, 255, 255)
    cx, cy = 32.0, 32.0
    for y in range(6, 44):
        for x in range(24, 58):
            dx = x - cx
            dy = y - cy
            ang = np.degrees(np.arctan2(dy, dx))
            if -102.0 <= ang <= 26.0:
                rad = np.hypot(dx, dy)
                t = 1.0 - abs(ang + 36.0) / 68.0
                half_w = max(0.8, 3.6 * t)
                dist = abs(rad - 21.0)
                if dist <= half_w * 0.45:
                    canvas[y, x] = white
                elif dist <= half_w * 0.85:
                    canvas[y, x] = gold if rad > 21.0 else cyan
                elif dist <= half_w + 1.0:
                    canvas[y, x] = rim


def make_sitting_character(base_idle_72: np.ndarray, dx_shift: int = -10, tilt_glasses: bool = False) -> np.ndarray:
    """Build seated-on-ground character preserving user's exact white shirt + slender dark sitting legs."""
    out = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    # Keep head, hair, and full user-refined white shirt (y=27..61 -> shifted down +2px to y=29..63)
    upper = base_idle_72[27:62, 8:50].copy()
    blit_rgba(out, upper, 8 + dx_shift, 29)
    # Splayed dark charcoal-plum sitting trousers cleanly tucked right under shirt hem (y=62..65)
    draw_ascii(out, PANTS_SITTING_ROWS, OUTFIT_PAL, 25 + dx_shift, 62)
    lx0 = 25 + dx_shift
    gy0 = 49
    if tilt_glasses:
        set_expression(out, lx0, gy0, "dizzy")
        out[gy0 + 6, lx0 + 11 : lx0 + 13] = (246, 224, 208, 255)
        out[gy0 + 7, lx0 + 11 : lx0 + 13] = (11, 10, 16, 255)
    return out


# ---------------------------------------------------------------------------
# Full 8-State Assembly
# ---------------------------------------------------------------------------
def build_all_states(
    source_dir: Path = SOURCE_CHAR_DIR,
) -> tuple[dict[str, dict[str, object]], dict[str, list[np.ndarray]]]:
    """Generate all 8 animation states and V2 manifest metadata."""
    for req_dir in (source_dir, SOURCE_162_DIR, SOURCE_141_DIR):
        if not req_dir.is_dir():
            raise FileNotFoundError(f"Missing prototype sprite source directory: {req_dir}")

    # -----------------------------------------------------------------------
    # 1. IDLE (7 frames): black hair + 16-2 glasses + 9-1 pure-white shirt + clean black pants
    # -----------------------------------------------------------------------
    idle_eye_y = (20, 19, 18, 18, 18, 19, 20)
    idle_frames: list[np.ndarray] = []
    for idx, ey in enumerate(idle_eye_y):
        raw = snap_native(source_dir / "idle" / format_frame_filename(idx))
        blk = recolor_hair_black(
            raw, torso_box=(17, ey + 7, 27, 39), face_box=(15, ey - 1, 30, ey + 6)
        )
        gl = apply_162_glasses(blk, lx0=15, gy0=ey - 1)
        dressed = apply_white_shirt_standing(gl, ey=ey)
        idle_frames.append(place_on_canvas(dressed, dx=10, dy=28))

    # -----------------------------------------------------------------------
    # 2. INTERACT (8 frames): cheerful bounce poses (white shirt + clean black pants!) + heart/sparkles
    # -----------------------------------------------------------------------
    happy_specs = (
        (52, 26, 82, False),
        (53, 24, 75, True),
        (40, 21, 69, True),
        (56, 22, 69, True),
        (57, 24, 73, True),
        (58, 26, 77, False),
        (59, 26, 82, False),
    )
    happy_bases: dict[int, np.ndarray] = {}
    for idx, lx0, gy0, is_jmp in happy_specs:
        raw = extract_character_without_spotlight(
            snap_native(source_dir / "skill" / format_frame_filename(idx)), idx
        )
        blk = recolor_hair_black(
            raw, torso_box=(lx0 + 2, gy0 + 8, lx0 + 12, gy0 + 20), face_box=(lx0, gy0, lx0 + 15, gy0 + 7)
        )
        gl = apply_162_glasses(blk, lx0=lx0, gy0=gy0)
        dressed = apply_white_shirt_to_skill_pose(gl, lx0=lx0, gy0=gy0, is_jump=is_jmp)
        happy_bases[idx] = place_on_canvas(dressed, dx=-1, dy=-33)

    interact_fx = (
        (52, None, None),
        (53, None, (46, 18)),
        (40, (31, 12), (48, 11)),
        (56, (33, 10), (19, 14)),
        (57, (34, 13), (47, 17)),
        (58, None, (20, 20)),
        (59, None, (46, 22)),
    )
    interact_frames: list[np.ndarray] = []
    for idx, heart_pt, spark_pt in interact_fx:
        canvas = happy_bases[idx].copy()
        if heart_pt is not None:
            draw_heart(canvas, heart_pt[0], heart_pt[1])
        if spark_pt is not None:
            draw_sparkle(canvas, spark_pt[0], spark_pt[1], size=2)
        interact_frames.append(canvas)
    interact_frames.append(idle_frames[0].copy())

    # -----------------------------------------------------------------------
    # 3. SLEEP (6 frames): closed U-eyes inside lensless 16-2 glasses + crisp Zzz
    # -----------------------------------------------------------------------
    def draw_z(canvas: np.ndarray, x0: int, y0: int, big: bool, col: tuple[int, int, int]) -> None:
        outline = (22, 32, 58)
        shape = ("#####", "...#.", "..#..", ".#...", "#####") if big else ("####", "..#.", ".#..", "####")
        pts = [(dx, dy) for dy, row in enumerate(shape) for dx, ch in enumerate(row) if ch == "#"]
        pset = set(pts)
        for dx, dy in pts:
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    if (dx + ox, dy + oy) not in pset:
                        px, py = x0 + dx + ox, y0 + dy + oy
                        if 2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2:
                            canvas[py, px, :3] = outline
                            canvas[py, px, 3] = 255
        for dx, dy in pts:
            px, py = x0 + dx, y0 + dy
            if 2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2:
                canvas[py, px, :3] = col
                canvas[py, px, 3] = 255

    sleep_frames: list[np.ndarray] = []
    for phase, bob in ((0, 0), (1, 0), (2, 1), (3, 1), (4, 0), (5, 0)):
        c = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
        if bob == 0:
            c[:] = idle_frames[0]
        else:
            c[62:, :] = idle_frames[0][62:, :]
            c[1:62, :] = idle_frames[0][0:61, :]
        set_expression(c, lx0=25, gy0=47 + bob, expr="sleep")
        if phase == 1:
            draw_z(c, 45, 29, False, (165, 222, 255))
        elif phase == 2:
            draw_z(c, 47, 23, False, (165, 222, 255))
        elif phase == 3:
            draw_z(c, 44, 29, False, (140, 200, 250))
            draw_z(c, 50, 16, True, (188, 234, 255))
        elif phase == 4:
            draw_z(c, 46, 24, False, (165, 222, 255))
            draw_z(c, 53, 10, True, (208, 242, 255))
        elif phase == 5:
            draw_z(c, 55, 7, True, (150, 210, 252))
        sleep_frames.append(c)

    # -----------------------------------------------------------------------
    # 4. ARCHERY (8 frames): curved wooden bow + wooden arrow + straw archery target bullseye hit
    #    Bow sits cleanly at chest height (x=32..46, y=47..64); target stands at x=58..69, y=47..66!
    # -----------------------------------------------------------------------
    base_arch = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    base_arch[:, : CANVAS_WIDTH - 4] = idle_frames[0][:, 4:]
    base_arch_up = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    base_arch_up[:, : CANVAS_WIDTH - 4] = idle_frames[2][:, 4:]

    archery_frames: list[np.ndarray] = []

    # f0: Archery target stands ahead; raise curved wooden bow at ready
    f0 = base_arch.copy()
    draw_archery_target(f0, 62, 55)
    draw_wooden_bow(f0, 33, 48, pose="rest")
    archery_frames.append(f0)

    # f1: Nock wooden arrow & start half-draw while crimson reticle locks onto bullseye
    f1 = base_arch_up.copy()
    draw_archery_target(f1, 62, 55)
    draw_wooden_bow(f1, 33, 47, pose="half")
    draw_wooden_arrow(f1, 34, 55, length=15)
    draw_crosshair_81(f1, 62, 55, radius=6, flash=False)
    archery_frames.append(f1)

    # f2: Full draw — taut bowstring pulled back, reticle tightening on bullseye
    f2 = base_arch_up.copy()
    draw_archery_target(f2, 62, 55)
    draw_wooden_bow(f2, 33, 47, pose="full")
    draw_wooden_arrow(f2, 32, 55, length=15)
    draw_crosshair_81(f2, 62, 55, radius=4, flash=False)
    archery_frames.append(f2)

    # f3: Hit-stop focus frame — glasses glint + glowing steel tip + flashing bullseye lock
    f3 = base_arch_up.copy()
    set_expression(f3, lx0=21, gy0=45, expr="glint")
    draw_archery_target(f3, 62, 55)
    draw_wooden_bow(f3, 33, 47, pose="full")
    draw_wooden_arrow(f3, 32, 55, length=15)
    draw_sparkle(f3, 48, 55, size=2, gold_col=(255, 240, 148, 255))
    draw_crosshair_81(f3, 62, 55, radius=3, flash=True)
    archery_frames.append(f3)

    # f4: Release! String snaps forward while wooden arrow streaks straight into the bullseye
    f4 = base_arch.copy()
    set_expression(f4, lx0=21, gy0=47, expr="squint")
    draw_archery_target(f4, 62, 55)
    draw_wooden_bow(f4, 32, 48, pose="release")
    draw_wooden_arrow(f4, 48, 55, length=13, with_trail=True)
    archery_frames.append(f4)

    # f5: BULLSEYE! Arrow sticks dead-center into target (1px impact recoil) + hit sparkles + happy smile
    f5 = base_arch.copy()
    set_expression(f5, lx0=21, gy0=47, expr="happy")
    draw_archery_target(f5, 62, 55, recoil_x=1, arrow_embedded=True, arrow_wobble=-1)
    draw_wooden_bow(f5, 33, 48, pose="rest")
    draw_sparkle(f5, 60, 45, size=2, gold_col=(255, 224, 84, 255))
    draw_sparkle(f5, 53, 50, size=1, gold_col=(255, 110, 140, 255))
    draw_sparkle(f5, 64, 62, size=1, gold_col=(135, 232, 255, 255))
    archery_frames.append(f5)

    # f6: Proud smile lowering wooden bow while arrow stays firmly planted in the bullseye
    f6 = base_arch.copy()
    set_expression(f6, lx0=21, gy0=47, expr="happy")
    draw_archery_target(f6, 62, 55, recoil_x=0, arrow_embedded=True, arrow_wobble=0)
    draw_wooden_bow(f6, 32, 49, pose="rest")
    archery_frames.append(f6)

    # f7: Smooth settle back to idle
    archery_frames.append(idle_frames[0].copy())

    # -----------------------------------------------------------------------
    # 5. SUN_UMBRELLA (8 frames): 角色7-5 adapted parasol canopy + 角色7-1 `> <` squint
    # -----------------------------------------------------------------------
    parasol = build_75_parasol_canopy()
    sun_frames: list[np.ndarray] = []

    def draw_parasol_behind(base_char: np.ndarray, canopy_y: int, pop_overshoot: bool = False) -> np.ndarray:
        c = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
        handle_x = 32
        for y in range(canopy_y + 10, 58):
            c[y, handle_x - 1] = (34, 24, 18, 255)
            c[y, handle_x] = (146, 98, 62, 255)
            c[y, handle_x + 1] = (34, 24, 18, 255)
        blit_rgba(c, base_char, 0, 0)
        if pop_overshoot:
            can = np.array(Image.fromarray(parasol).resize((36, 14), Image.Resampling.NEAREST))
            blit_rgba(c, can, 14, canopy_y - 1)
        else:
            blit_rgba(c, parasol, 15, canopy_y)
        return c

    s0 = idle_frames[0].copy()
    draw_sun(s0, 58, 12, pulse=0)
    sun_frames.append(s0)

    # f1: Harsh sunlight -> shrinks 1px + 7-1 `> <` squint + connected white-sleeved arm shielding eyes!
    s1 = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    s1[62:, :] = idle_frames[0][62:, :]
    s1[1:62, :] = idle_frames[0][0:61, :]
    set_expression(s1, lx0=25, gy0=48, expr="squint")
    draw_sun(s1, 58, 12, pulse=1)
    draw_sweat_drop(s1, 46, 40)
    # Connected white-sleeved forearm curving up from right shoulder (exact user shirt palette!)
    draw_ascii(
        s1,
        (
            "...###.",
            "..#PPP#",
            "..#WPP#",
            ".#DWW#.",
            ".#LWL#.",
            "#MLD#..",
            "#DL#...",
            "###....",
        ),
        {"#": O, "P": SK, "W": W0, "L": W1, "D": W3, "M": W4},
        36,
        46,
    )
    sun_frames.append(s1)

    s2 = idle_frames[0].copy()
    set_expression(s2, lx0=25, gy0=47, expr="squint")
    draw_sun(s2, 58, 12, pulse=0)
    draw_sweat_drop(s2, 46, 40)
    for y in range(32, 54):
        s2[y, 43] = (22, 26, 40, 255)
        s2[y, 44] = (104, 192, 245, 255) if y % 3 != 0 else (255, 254, 246, 255)
        s2[y, 45] = (66, 146, 212, 255)
        s2[y, 46] = (22, 26, 40, 255)
    s2[30:32, 44:46] = (242, 206, 98, 255)
    sun_frames.append(s2)

    s3_base = idle_frames[2].copy()
    set_expression(s3_base, lx0=25, gy0=45, expr="happy")
    s3 = draw_parasol_behind(s3_base, canopy_y=16, pop_overshoot=True)
    draw_sun(s3, 58, 12, pulse=1)
    draw_sparkle(s3, 12, 22, size=1, gold_col=(185, 238, 255, 255))
    draw_sparkle(s3, 51, 24, size=1, gold_col=(185, 238, 255, 255))
    sun_frames.append(s3)

    for idx_c, (cy_off, pulse_i, expr_name) in enumerate(((18, 0, "happy"), (17, 1, "happy"), (18, 0, "glint"))):
        base_cozy = idle_frames[0 if idx_c != 1 else 2].copy()
        set_expression(base_cozy, lx0=25, gy0=47 if idx_c != 1 else 45, expr=expr_name)
        sc = draw_parasol_behind(base_cozy, canopy_y=cy_off, pop_overshoot=False)
        draw_sun(sc, 58, 12, pulse=pulse_i)
        sun_frames.append(sc)

    sun_frames.append(idle_frames[0].copy())

    # -----------------------------------------------------------------------
    # 6. BIKE_FALL (10 frames): mint-teal pixel bicycle (spoked wheels + basket) + sit-fall + stars
    # -----------------------------------------------------------------------
    bicycle_0 = build_pixel_bicycle(spoke_phase=0)
    bicycle_1 = build_pixel_bicycle(spoke_phase=1)
    bike_pil_0 = Image.fromarray(bicycle_0)
    bike_wheelie = np.array(bike_pil_0.rotate(20, resample=Image.Resampling.NEAREST, expand=True))
    # Exact 180-degree pixel-perfect flip keeps every 1px rim & spoke razor sharp (zero downscale breaks!)
    bike_crashed_sm_0 = bicycle_0[::-1, ::-1].copy()
    bike_crashed_sm_1 = bicycle_1[::-1, ::-1].copy()

    def compose_riding(
        bike_arr: np.ndarray, bx: int, by: int, rx: int, ry: int, expr: str | None = None
    ) -> np.ndarray:
        c = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
        rider = idle_frames[0].copy()
        if expr is not None:
            set_expression(rider, lx0=25, gy0=47, expr=expr)
        rider_crop = rider[28:64, 10:49].copy()
        # Draw bicycle frame & wheels behind rider, then place rider on saddle, then overlay handlebars/basket
        blit_rgba(c, bike_arr, bx, by)
        blit_rgba(c, rider_crop, rx, ry)
        front_cut = max(0, bike_arr.shape[1] - 15)
        front_overlay = np.zeros_like(bike_arr)
        front_overlay[:, front_cut:] = bike_arr[:, front_cut:]
        blit_rgba(c, front_overlay, bx, by)
        return c

    bike_frames: list[np.ndarray] = []

    bf0 = compose_riding(bicycle_0, bx=16, by=40, rx=11, ry=23, expr="happy")
    draw_dust_puff(bf0, 11, 63, radius=3)
    draw_dust_puff(bf0, 6, 65, radius=2)
    bike_frames.append(bf0)

    bf1 = compose_riding(bicycle_1, bx=18, by=39, rx=13, ry=22, expr="happy")
    draw_dust_puff(bf1, 13, 63, radius=4)
    draw_dust_puff(bf1, 7, 64, radius=2)
    draw_ascii(
        bf1,
        (".###.", "#GGG#", "#DDD#", ".###."),
        {"#": O, "G": (146, 152, 166, 255), "D": (96, 102, 118, 255)},
        61,
        63,
    )
    bike_frames.append(bf1)

    bf2 = compose_riding(bike_wheelie, bx=14, by=30, rx=12, ry=19, expr="shock")
    draw_dust_puff(bf2, 57, 63, radius=3)
    draw_ascii(
        bf2,
        (".#.", "#R#", "#R#", "#R#", "#R#", ".#.", "#R#", ".#."),
        {"#": O, "R": (244, 58, 72, 255)},
        31,
        8,
    )
    bike_frames.append(bf2)

    bf3 = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    blit_rgba(bf3, bike_wheelie, 18, 32)
    rider_air = happy_bases[40].copy()
    set_expression(rider_air, lx0=20, gy0=36, expr="shock")
    blit_rgba(bf3, rider_air[20:64, 5:48], 6, 8)
    draw_dust_puff(bf3, 24, 63, radius=3)
    bike_frames.append(bf3)

    bf4 = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    blit_rgba(bf4, bike_crashed_sm_0, 30, 40)
    sit_crash = make_sitting_character(idle_frames[0], dx_shift=-9, tilt_glasses=True)
    blit_rgba(bf4, sit_crash, 0, 0)
    draw_dust_puff(bf4, 10, 62, radius=4)
    draw_dust_puff(bf4, 42, 63, radius=4)
    draw_sparkle(bf4, 34, 48, size=5, gold_col=(255, 224, 84, 255))
    draw_sparkle(bf4, 24, 28, size=2, gold_col=(255, 245, 160, 255))
    bike_frames.append(bf4)

    star_orbits = (
        ((14, 24, 2), (32, 22, 1)),
        ((23, 20, 2), (24, 27, 1)),
        ((33, 24, 2), (14, 22, 1)),
    )
    for idx_o, (st1, st2) in enumerate(star_orbits):
        bf = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
        blit_rgba(bf, bike_crashed_sm_1 if idx_o % 2 == 0 else bike_crashed_sm_0, 30, 40)
        sit_c = make_sitting_character(idle_frames[0], dx_shift=-9, tilt_glasses=(idx_o < 2))
        if idx_o == 2:
            set_expression(sit_c, lx0=16, gy0=49, expr="squint")
            draw_sweat_drop(sit_c, 35, 43)
        blit_rgba(bf, sit_c, 0, 0)
        draw_sparkle(bf, st1[0], st1[1], size=st1[2], gold_col=(255, 226, 84, 255))
        draw_sparkle(bf, st2[0], st2[1], size=st2[2], gold_col=(255, 200, 64, 255))
        bike_frames.append(bf)

    bf8 = idle_frames[0].copy()
    set_expression(bf8, lx0=25, gy0=47, expr="glint")
    draw_dust_puff(bf8, 17, 64, radius=2)
    bike_frames.append(bf8)

    bike_frames.append(idle_frames[0].copy())

    # -----------------------------------------------------------------------
    # 7. READING (8 looping frames): 角色16-2 book + 14-4 hold + 16-1 lowered gaze & `...` bubble
    # -----------------------------------------------------------------------
    reading_frames: list[np.ndarray] = []
    read_plan = (
        (0, "reading_left", 0, 1, False),
        (0, "reading", 0, 2, False),
        (2, "reading", 0, 3, False),
        (2, "reading", 1, 0, False),
        (0, "reading_left", 2, 0, False),
        (0, "reading", 0, 0, False),
        (2, "happy", 0, 0, True),
        (0, "reading_left", 0, 0, False),
    )
    for base_i, expr_n, pturn, dots, add_glint in read_plan:
        rc = idle_frames[base_i].copy()
        gy = 47 if base_i == 0 else 45
        set_expression(rc, lx0=25, gy0=gy, expr=expr_n)
        if add_glint:
            set_expression(rc, lx0=25, gy0=gy, expr="glint")
        draw_open_book(rc, 25, 54, page_turn=pturn)
        if dots > 0:
            draw_thought_dots(rc, 45, 24, n_dots=dots)
        reading_frames.append(rc)

    # -----------------------------------------------------------------------
    # 8. BADMINTON (8 frames): 角色2-4 jump smash cadence + 1.5x slim-frame racket + smash arc
    # -----------------------------------------------------------------------
    badminton_frames: list[np.ndarray] = []

    bm0 = idle_frames[0].copy()
    draw_badminton_racket(bm0, 39, 39, "ready")
    draw_shuttlecock(bm0, 61, 14, facing_right=False)
    badminton_frames.append(bm0)

    bm1 = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    bm1[62:, :] = idle_frames[0][62:, :]
    bm1[1:62, :] = idle_frames[0][0:61, :]
    draw_badminton_racket(bm1, 4, 34, "back")
    draw_shuttlecock(bm1, 53, 20, facing_right=False)
    badminton_frames.append(bm1)

    bm2 = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    jmp_crop = happy_bases[40][20:65, 6:48].copy()
    blit_rgba(bm2, jmp_crop, 7, 14)
    draw_badminton_racket(bm2, 36, 9, "high")
    draw_shuttlecock(bm2, 50, 14, facing_right=False)
    draw_dust_puff(bm2, 24, 64, radius=2)
    badminton_frames.append(bm2)

    bm3 = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    blit_rgba(bm3, jmp_crop, 8, 13)
    set_expression(bm3, lx0=22, gy0=29, expr="squint")
    draw_smash_arc_144(bm3)
    draw_badminton_racket(bm3, 40, 26, "follow")
    draw_sparkle(bm3, 52, 24, size=4, gold_col=(140, 234, 255, 255))
    badminton_frames.append(bm3)

    bm4 = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    jmp2 = happy_bases[57][20:66, 6:50].copy()
    blit_rgba(bm4, jmp2, 8, 18)
    draw_badminton_racket(bm4, 38, 38, "follow")
    # Crisp downward-right smash speed streak matching the overhead smash arc
    for step in range(15):
        sx = 50 + step
        sy = 26 + int(round(step * 1.65))
        if 2 <= sx < CANVAS_WIDTH - 2 and 2 <= sy < CANVAS_HEIGHT - 2:
            bm4[sy, sx] = (255, 255, 255, 255)
            if sy - 1 >= 2:
                bm4[sy - 1, sx] = (120, 228, 255, 255)
            if sx - 1 >= 2 and step >= 3:
                bm4[sy, sx - 1] = (120, 228, 255, 255)
    draw_shuttlecock(bm4, 65, 53, facing_right=True)
    badminton_frames.append(bm4)

    bm5 = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)
    bm5[62:, :] = idle_frames[0][62:, :]
    bm5[1:62, :] = idle_frames[0][0:61, :]
    draw_badminton_racket(bm5, 39, 41, "ready")
    draw_dust_puff(bm5, 16, 64, radius=3)
    draw_dust_puff(bm5, 43, 64, radius=3)
    badminton_frames.append(bm5)

    bm6 = idle_frames[0].copy()
    set_expression(bm6, lx0=25, gy0=47, expr="happy")
    draw_badminton_racket(bm6, 39, 39, "ready")
    draw_sparkle(bm6, 56, 31, size=2)
    badminton_frames.append(bm6)

    badminton_frames.append(idle_frames[0].copy())

    # -----------------------------------------------------------------------
    # V2 Manifest Metadata (8 States)
    # -----------------------------------------------------------------------
    states_meta: dict[str, dict[str, object]] = {
        "idle": {
            "label": "待机",
            "description": "自然轻呼吸待机，黑发配绿色发卡、无镜片黑框眼镜、纯白衬衣与利落黑裤",
            "fps": 7,
            "loop": True,
            "next_state": None,
            "motion": "none",
            "move_speed": 0.0,
        },
        "interact": {
            "label": "互动",
            "description": "开心跳起微笑，冒出像素红心与金色星光",
            "fps": 9,
            "loop": False,
            "next_state": "idle",
            "motion": "none",
            "move_speed": 0.0,
        },
        "sleep": {
            "label": "睡觉",
            "description": "隔着黑框眼镜闭眼轻呼吸打盹，飘出蓝色Zzz气泡",
            "fps": 3,
            "loop": True,
            "next_state": None,
            "motion": "none",
            "move_speed": 0.0,
        },
        "archery": {
            "label": "彩蛋1",
            "description": "举起传统弯木弓搭箭拉弦瞄准，松弦射出木箭命中红色准星",
            "fps": 7,
            "loop": False,
            "next_state": "idle",
            "motion": "none",
            "move_speed": 0.0,
        },
        "sun_umbrella": {
            "label": "彩蛋2",
            "description": "大太阳冒出时眯眼抬手挡光冒汗，撑开天蓝拼色遮阳伞安心乘凉",
            "fps": 5,
            "loop": False,
            "next_state": "idle",
            "motion": "none",
            "move_speed": 0.0,
        },
        "bike_fall": {
            "label": "彩蛋3",
            "description": "骑着薄荷绿像素小单车压石子翘头翻倒，坐地歪眼镜转金星后起身",
            "fps": 6,
            "loop": False,
            "next_state": "idle",
            "motion": "none",
            "move_speed": 0.0,
        },
        "reading": {
            "label": "彩蛋4",
            "description": "双手捧起蓝金厚书专注阅读、抬手翻页并露出会心微笑（循环）",
            "fps": 3,
            "loop": True,
            "next_state": None,
            "motion": "none",
            "move_speed": 0.0,
        },
        "badminton": {
            "label": "彩蛋5",
            "description": "持拍屈膝起跳大力挥拍扣杀，拉出实心白青金月牙弧光并稳稳落地",
            "fps": 8,
            "loop": False,
            "next_state": "idle",
            "motion": "none",
            "move_speed": 0.0,
        },
    }

    frames_by_state: dict[str, list[np.ndarray]] = {
        "idle": idle_frames,
        "interact": interact_frames,
        "sleep": sleep_frames,
        "archery": archery_frames,
        "sun_umbrella": sun_frames,
        "bike_fall": bike_frames,
        "reading": reading_frames,
        "badminton": badminton_frames,
    }
    return states_meta, frames_by_state


def generate_default_pet(pet_id: str = DEFAULT_PET_ID) -> Path:
    """Write all customized sprite PNGs and V2 `manifest.json` idempotently."""
    pet_dir = get_pet_dir(pet_id)
    pet_dir.mkdir(parents=True, exist_ok=True)

    states_meta, frames_by_state = build_all_states()

    # Remove stale state subdirectories (e.g., old roll / spotlight / drone_buddy)
    declared_states = set(states_meta.keys())
    for child in list(pet_dir.iterdir()):
        if child.is_dir() and child.name not in declared_states:
            shutil.rmtree(child)

    for state_name, frames in frames_by_state.items():
        state_dir = pet_dir / state_name
        if state_dir.exists():
            shutil.rmtree(state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        for idx, rgba in enumerate(frames):
            rgba = rgba.copy()
            rgba[0, :, :] = 0
            rgba[-1, :, :] = 0
            rgba[:, 0, :] = 0
            rgba[:, -1, :] = 0
            rgba[:, :, 3] = np.where(rgba[:, :, 3] > 127, 255, 0).astype(np.uint8)
            Image.fromarray(rgba).save(state_dir / format_frame_filename(idx))

    manifest = {
        "schema_version": V2_SCHEMA_VERSION,
        "name": PET_NAME,
        "description": PET_DESCRIPTION,
        "frame_size": [CANVAS_WIDTH, CANVAS_HEIGHT],
        "default_state": DEFAULT_STATE,
        "states": states_meta,
    }
    (pet_dir / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return pet_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 8-state customized default pixel pet assets."
    )
    parser.add_argument(
        "--pet-id",
        default=DEFAULT_PET_ID,
        help=f"Target pet directory under assets/pets/ (default: {DEFAULT_PET_ID}).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run strict asset integrity verification immediately after generation.",
    )
    args = parser.parse_args(argv)

    pet_dir = generate_default_pet(pet_id=args.pet_id)
    rel_dir = pet_dir.relative_to(_PROJECT_ROOT) if pet_dir.is_relative_to(_PROJECT_ROOT) else pet_dir
    print(f"[OK] Generated 8-state customized default pet assets in '{rel_dir}'.")

    if args.verify:
        scripts_dir = Path(__file__).resolve().parent
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from verify_assets import verify_pet_assets

        report = verify_pet_assets(pet_id=args.pet_id, strict_pixel_art=True)
        report.print_summary(_PROJECT_ROOT)
        return 0 if report.ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
