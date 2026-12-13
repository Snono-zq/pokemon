"""Deterministic sprite generator for `pet_1` (previous version pack).

Restores the previous 6-state customized version of `角色9-3` cleanly into
`assets/pets/pet_1/` without touching `assets/pets/default/`:
- Prototype: `asset/角色9-3/` (72x72 exact 1:1 native pixel grid).
- Hair: Multi-tone glossy obsidian black with original green hairpin accent preserved.
- Glasses: `角色16-2`'s rounded-octagonal jet-black, lensless glasses frame.
- Outfit: `角色9-3`'s original white/black/gold outfit preserved intact.
- 6 States (3 base + previous 3 extended actions, 43 frames total):
  1. `idle` (待机, 7f, loop)
  2. `interact` (互动, 8f -> idle)
  3. `sleep` (睡觉, 6f, loop)
  4. `roll` (翻滚, 8f -> idle)
  5. `spotlight` (聚光灯舞, 8f -> idle)
  6. `drone_buddy` (无人机陪伴, 6f, loop)

Usage (from `pixel_desktop_pet/`):
    python -B scripts/generate_pet_1.py --verify
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Final, Sequence

import numpy as np
from PIL import Image

_PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_SCRIPTS_DIR: Final[Path] = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from src.asset_protocol import (  # noqa: E402
    DEFAULT_FRAME_SIZE,
    DEFAULT_STATE,
    MANIFEST_FILENAME,
    V2_SCHEMA_VERSION,
    format_frame_filename,
    get_pet_dir,
)
from generate_default_pet import (  # noqa: E402
    FRAME_BLACK,
    GLASSES_162_COORDS,
    SKIN_BLUSH,
    SKIN_MAIN,
    SOURCE_CHAR_DIR,
    _map_lum_to_black_hair,
    apply_162_glasses,
    build_spotlight_beam_mask,
    clean_skill_debris,
    draw_heart,
    draw_sparkle,
    extract_character_without_spotlight,
    place_on_canvas,
    recolor_hair_black,
    rgb_to_hsv,
    snap_native,
)

PET_1_ID: Final[str] = "pet_1"
CANVAS_WIDTH: Final[int] = DEFAULT_FRAME_SIZE[0]   # 72
CANVAS_HEIGHT: Final[int] = DEFAULT_FRAME_SIZE[1]  # 72

PET_1_NAME: Final[str] = "黑发眼镜娘 (初版6动作)"
PET_1_DESCRIPTION: Final[str] = (
    "以角色9-3为原型提取的72x72原生像素序列帧：黑发丸子头与绿色发卡、"
    "替换为角色16-2无镜片黑框眼镜、保留原版白黑金饰服装，"
    "包含待机/互动/睡觉与翻滚/聚光灯舞/无人机陪伴共6组动作。"
)

# Compact 13x5 lensless black frame for tucked/upside-down roll frames
GLASSES_ROLL_COORDS: Final[tuple[tuple[int, int], ...]] = (
    (1, 0), (2, 0), (3, 0),            (9, 0),  (10, 0), (11, 0),
    (0, 1), (4, 1),                    (8, 1),  (12, 1),
    (0, 2), (4, 2), (5, 2), (6, 2), (7, 2), (8, 2), (12, 2),
    (0, 3), (4, 3),                    (8, 3),  (12, 3),
    (1, 4), (2, 4), (3, 4),            (9, 4),  (10, 4), (11, 4),
)


def _recolor_hair_black_with_protect(
    img: np.ndarray,
    torso_box: tuple[int, int, int, int] | None = None,
    face_box: tuple[int, int, int, int] | None = None,
    protect_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Recolor hair to black while honoring an extra spotlight/drone protection mask."""
    if protect_mask is None:
        return recolor_hair_black(img, torso_box=torso_box, face_box=face_box)
    # Recolor normally, then restore protected spotlight/drone pixels verbatim
    recolored = recolor_hair_black(img, torso_box=torso_box, face_box=face_box)
    recolored[protect_mask] = img[protect_mask]
    return recolored


def process_roll_frame(raw: np.ndarray, idx: int) -> np.ndarray:
    """Recolor hair to black and apply lensless black glasses frames across all 8 roll frames."""
    out = raw.copy()
    height, width = out.shape[:2]
    alpha = out[:, :, 3] > 0
    rgb = out[:, :, :3]
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    hue, sat, val = rgb_to_hsv(rgb)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    yy, xx = np.indices((height, width))

    prot = np.zeros((height, width), dtype=bool)
    prot |= alpha & (g > r + 10) & (g > b + 15)
    prot |= alpha & (b > r + 15) & (b > 155)
    dust_zone = (xx <= 21) | (yy >= 35) | (yy <= 16)
    prot |= alpha & dust_zone & (b >= r - 2) & (sat < 0.28)

    phase = idx % 4
    if phase == 0:
        face_region = (xx >= 18) & (xx <= 37) & (yy >= 28) & (yy <= 43)
        prot |= face_region & alpha & (
            ((sat < 0.28) & (val > 0.72))
            | ((hue < 24.0) & (val > 0.55))
            | ((g - b) < 28)
        )
        hair = alpha & ~prot & (
            ((hue >= 14.0) & (hue <= 62.0) & (sat >= 0.08) & (val >= 0.20) & ((r - b) >= 12))
            | ((yy < 30) & (xx >= 14) & (xx <= 36) & (lum >= 165) & (sat < 0.30))
        )
    elif phase == 1:
        face_region = (xx >= 17) & (xx <= 35) & (yy >= 33) & (yy <= 44)
        prot |= face_region & alpha & (((hue < 22.0) & (val > 0.55)) | ((sat < 0.20) & (val > 0.75)))
        hair = alpha & ~prot & (hue >= 14.0) & (hue <= 62.0) & (sat >= 0.12) & (val >= 0.20) & ((r - b) >= 12)
    elif phase == 2:
        hair = alpha & ~prot & (
            ((hue >= 12.0) & (hue <= 64.0) & (sat >= 0.10) & (val >= 0.20) & ((r - b) >= 10))
            | ((xx >= 12) & (xx <= 32) & (yy >= 12) & (yy <= 34) & (lum >= 160))
        )
    else:
        face_oval = (((xx - 27.5) / 8.5) ** 2 + ((yy - 22.0) / 8.5) ** 2) <= 1.0
        skin_in_oval = face_oval & alpha & (
            ((val > 0.74) & (sat < 0.24) & ((g - b) < 26))
            | ((hue < 20.0) & (val > 0.52))
            | ((b >= r - 4) & (val > 0.78))
        )
        inner_face = (xx >= 21) & (xx <= 33) & (yy >= 16) & (yy <= 28) & (lum > 185) & ((g - b) < 30)
        prot |= skin_in_oval | inner_face
        hair = alpha & ~prot & (hue >= 15.0) & (hue <= 62.0) & (sat >= 0.12) & (val >= 0.20) & ((r - b) >= 14)

    cand = alpha & ~prot & (hue >= 12.0) & (hue <= 70.0) & (sat >= 0.08) & ((r - b) >= 8)
    for _ in range(2):
        padded = np.pad(hair.astype(np.int32), 1, mode="constant")
        nbrs = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
            + padded[1:-1, :-2] + padded[1:-1, 2:]
            + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        )
        hair |= cand & (nbrs >= 2)

    ys, xs = np.where(hair)
    for y, x in zip(ys, xs):
        out[y, x, :3] = _map_lum_to_black_hair(float(lum[y, x]))

    if phase == 0:
        ey_base = 35 if idx == 0 else 34
        for y in range(ey_base - 2, min(height, ey_base + 5)):
            for x in range(21, min(width, 37)):
                if out[y, x, 3] == 0:
                    continue
                rr, gg, bb = [int(c) for c in out[y, x, :3]]
                ll = 0.299 * rr + 0.587 * gg + 0.114 * bb
                ss = (max(rr, gg, bb) - min(rr, gg, bb)) / max(1, max(rr, gg, bb))
                if 70 <= ll <= 190 and ss <= 0.22 and 22 <= x <= 35:
                    out[y, x, :3] = SKIN_MAIN
        for dx, dy in GLASSES_ROLL_COORDS:
            px, py = 23 + dx, ey_base + dy
            if 0 <= px < width and 0 <= py < height and out[py, px, 3] > 0:
                out[py, px, :3] = FRAME_BLACK
    elif phase == 3:
        ey_base = 15 if idx == 3 else 14
        for y in range(ey_base - 1, min(height, ey_base + 5)):
            for x in range(23, min(width, 38)):
                if out[y, x, 3] == 0:
                    continue
                rr, gg, bb = [int(c) for c in out[y, x, :3]]
                ll = 0.299 * rr + 0.587 * gg + 0.114 * bb
                ss = (max(rr, gg, bb) - min(rr, gg, bb)) / max(1, max(rr, gg, bb))
                if 65 <= ll <= 175 and ss <= 0.24:
                    out[y, x, :3] = SKIN_MAIN
        for dx, dy in GLASSES_ROLL_COORDS:
            px, py = 24 + dx, ey_base + dy
            if 0 <= px < width and 0 <= py < height and out[py, px, 3] > 0:
                out[py, px, :3] = FRAME_BLACK

    return out


def make_sleep_frame(base_idle_72: np.ndarray, z_phase: int, bob_dy: int = 0) -> np.ndarray:
    """Build peaceful sleeping pose with closed eyes inside lensless 16-2 glasses + crisp Zzz."""
    out = np.zeros_like(base_idle_72)
    if bob_dy == 0:
        out[:] = base_idle_72
    else:
        out[62:, :] = base_idle_72[62:, :]
        out[1:62, :] = base_idle_72[0:61, :]

    lx0 = 25
    gy0 = 47 + bob_dy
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
        out[py, px, :3] = SKIN_MAIN
        out[py, px, 3] = 255
    for dx in (2, 3, 4, 11, 12):
        out[gy0 + 4, lx0 + dx, :3] = SKIN_BLUSH

    lash = np.array([32, 26, 38], dtype=np.uint8)
    for dx, dy in ((2, 3), (3, 3), (4, 3), (1, 2), (5, 2), (10, 2), (11, 3), (12, 3), (13, 2)):
        out[gy0 + dy, lx0 + dx, :3] = lash

    for dx, dy in GLASSES_162_COORDS:
        out[gy0 + dy, lx0 + dx, :3] = FRAME_BLACK
        out[gy0 + dy, lx0 + dx, 3] = 255

    for mx in range(lx0 + 6, lx0 + 10):
        for my in range(gy0 + 5, gy0 + 8):
            r, g, _ = [int(c) for c in out[my, mx, :3]]
            if r > 140 and g < 120:
                out[my, mx, :3] = SKIN_MAIN
    out[gy0 + 6, lx0 + 7, :3] = np.array([196, 112, 118], dtype=np.uint8)
    out[gy0 + 6, lx0 + 8, :3] = np.array([196, 112, 118], dtype=np.uint8)

    def draw_z(x0: int, y0: int, big: bool, col: tuple[int, int, int]) -> None:
        outline = (22, 32, 58)
        shape = ("#####", "...#.", "..#..", ".#...", "#####") if big else ("####", "..#.", ".#..", "####")
        pts = [(dx, dy) for dy, row in enumerate(shape) for dx, ch in enumerate(row) if ch == "#"]
        pt_set = set(pts)
        for dx, dy in pts:
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    if (dx + ox, dy + oy) not in pt_set:
                        px, py = x0 + dx + ox, y0 + dy + oy
                        if 2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2:
                            out[py, px, :3] = outline
                            out[py, px, 3] = 255
        for dx, dy in pts:
            px, py = x0 + dx, y0 + dy
            if 2 <= px < CANVAS_WIDTH - 2 and 2 <= py < CANVAS_HEIGHT - 2:
                out[py, px, :3] = col
                out[py, px, 3] = 255

    if z_phase == 1:
        draw_z(45, 29, False, (165, 222, 255))
    elif z_phase == 2:
        draw_z(47, 23, False, (165, 222, 255))
    elif z_phase == 3:
        draw_z(44, 29, False, (140, 200, 250))
        draw_z(50, 16, True, (188, 234, 255))
    elif z_phase == 4:
        draw_z(46, 24, False, (165, 222, 255))
        draw_z(53, 10, True, (208, 242, 255))
    elif z_phase == 5:
        draw_z(55, 7, True, (150, 210, 252))

    return out


def build_pet_1_states(
    source_dir: Path = SOURCE_CHAR_DIR,
) -> tuple[dict[str, dict[str, object]], dict[str, list[np.ndarray]]]:
    """Generate the restored previous-version 6 states with original 角色9-3 outfit."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Missing prototype sprite source directory: {source_dir}")

    # 1. IDLE (7 frames)
    idle_eye_y = (20, 19, 18, 18, 18, 19, 20)
    idle_frames: list[np.ndarray] = []
    for idx, ey in enumerate(idle_eye_y):
        raw = snap_native(source_dir / "idle" / format_frame_filename(idx))
        blk = recolor_hair_black(
            raw, torso_box=(17, ey + 7, 27, 39), face_box=(15, ey - 1, 30, ey + 6)
        )
        with_gl = apply_162_glasses(blk, lx0=15, gy0=ey - 1)
        idle_frames.append(place_on_canvas(with_gl, dx=10, dy=28))

    # 2. SPOTLIGHT (8 frames)
    spot_specs = (
        (52, 26, 82),
        (53, 24, 75),
        (40, 21, 69),
        (56, 22, 69),
        (57, 24, 73),
        (58, 26, 77),
        (44, 26, 77),
        (59, 26, 82),
    )
    spotlight_frames: list[np.ndarray] = []
    for idx, lx0, gy0 in spot_specs:
        raw = clean_skill_debris(
            snap_native(source_dir / "skill" / format_frame_filename(idx)), idx
        )
        beam = build_spotlight_beam_mask(raw)
        blk = _recolor_hair_black_with_protect(
            raw,
            torso_box=(lx0 + 2, gy0 + 8, lx0 + 12, gy0 + 20),
            face_box=(lx0, gy0, lx0 + 15, gy0 + 7),
            protect_mask=beam,
        )
        with_gl = apply_162_glasses(blk, lx0=lx0, gy0=gy0)
        spotlight_frames.append(place_on_canvas(with_gl, dx=-1, dy=-33))

    # 3. INTERACT (8 frames)
    clean_happy_bases: dict[int, np.ndarray] = {}
    for idx, lx0, gy0 in (
        (52, 26, 82),
        (53, 24, 75),
        (40, 21, 69),
        (56, 22, 69),
        (57, 24, 73),
        (58, 26, 77),
        (59, 26, 82),
    ):
        raw = extract_character_without_spotlight(
            snap_native(source_dir / "skill" / format_frame_filename(idx)), idx
        )
        blk = recolor_hair_black(
            raw,
            torso_box=(lx0 + 2, gy0 + 8, lx0 + 12, gy0 + 20),
            face_box=(lx0, gy0, lx0 + 15, gy0 + 7),
        )
        with_gl = apply_162_glasses(blk, lx0=lx0, gy0=gy0)
        clean_happy_bases[idx] = place_on_canvas(with_gl, dx=-1, dy=-33)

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
        canvas = clean_happy_bases[idx].copy()
        if heart_pt is not None:
            draw_heart(canvas, heart_pt[0], heart_pt[1])
        if spark_pt is not None:
            draw_sparkle(canvas, spark_pt[0], spark_pt[1], size=2)
        interact_frames.append(canvas)
    interact_frames.append(idle_frames[0].copy())

    # 4. SLEEP (6 frames)
    sleep_frames = [
        make_sleep_frame(idle_frames[0], z_phase=0, bob_dy=0),
        make_sleep_frame(idle_frames[0], z_phase=1, bob_dy=0),
        make_sleep_frame(idle_frames[0], z_phase=2, bob_dy=1),
        make_sleep_frame(idle_frames[0], z_phase=3, bob_dy=1),
        make_sleep_frame(idle_frames[0], z_phase=4, bob_dy=0),
        make_sleep_frame(idle_frames[0], z_phase=5, bob_dy=0),
    ]

    # 5. ROLL (8 frames)
    roll_frames: list[np.ndarray] = []
    for idx in range(8):
        raw = snap_native(source_dir / "roll" / format_frame_filename(idx))
        blk = process_roll_frame(raw, idx)
        roll_frames.append(place_on_canvas(blk, dx=11, dy=21))

    # 6. DRONE_BUDDY (6 looping frames)
    s52 = clean_skill_debris(snap_native(source_dir / "skill" / "frame_52.png"), 52)
    s59 = clean_skill_debris(snap_native(source_dir / "skill" / "frame_59.png"), 59)
    drone_52 = s52[36:48, 40:50].copy()
    drone_59 = s59[37:49, 47:57].copy()

    base_d0 = clean_happy_bases[52]
    base_d1 = clean_happy_bases[59]
    drone_frames: list[np.ndarray] = []
    for base_c, dr, dx0, dy0 in (
        (base_d0, drone_52, 42, 6),
        (base_d0, drone_52, 43, 5),
        (base_d1, drone_59, 45, 4),
        (base_d1, drone_59, 46, 5),
        (base_d1, drone_59, 45, 7),
        (base_d0, drone_52, 43, 7),
    ):
        canvas = base_c.copy()
        dh, dw = dr.shape[:2]
        for y in range(dh):
            for x in range(dw):
                if dr[y, x, 3] > 0:
                    canvas[dy0 + y, dx0 + x] = dr[y, x]
        drone_frames.append(canvas)

    states_meta: dict[str, dict[str, object]] = {
        "idle": {
            "label": "待机",
            "description": "自然轻呼吸待机，黑发配绿色发卡与无镜片黑框眼镜",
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
            "description": "隔着黑框眼镜闭眼安静打盹，飘出蓝色Zzz气泡",
            "fps": 3,
            "loop": True,
            "next_state": None,
            "motion": "none",
            "move_speed": 0.0,
        },
        "roll": {
            "label": "翻滚",
            "description": "蜷缩翻滚一圈并踢起像素尘块",
            "fps": 10,
            "loop": False,
            "next_state": "idle",
            "motion": "none",
            "move_speed": 0.0,
        },
        "spotlight": {
            "label": "聚光灯舞",
            "description": "兔耳迷你无人机打下彩色聚光灯，跟着节奏开心跳动",
            "fps": 8,
            "loop": False,
            "next_state": "idle",
            "motion": "none",
            "move_speed": 0.0,
        },
        "drone_buddy": {
            "label": "无人机陪伴",
            "description": "迷你无人机在头顶安静悬停陪伴，循环待机展示",
            "fps": 5,
            "loop": True,
            "next_state": None,
            "motion": "none",
            "move_speed": 0.0,
        },
    }

    frames_by_state: dict[str, list[np.ndarray]] = {
        "idle": idle_frames,
        "interact": interact_frames,
        "sleep": sleep_frames,
        "roll": roll_frames,
        "spotlight": spotlight_frames,
        "drone_buddy": drone_frames,
    }
    return states_meta, frames_by_state


def generate_pet_1(pet_id: str = PET_1_ID) -> Path:
    """Write restored previous-version sprite pack into `assets/pets/<pet_id>/`."""
    pet_dir = get_pet_dir(pet_id)
    pet_dir.mkdir(parents=True, exist_ok=True)

    states_meta, frames_by_state = build_pet_1_states()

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
        "name": PET_1_NAME,
        "description": PET_1_DESCRIPTION,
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
        description="Restore previous 6-state customized pet pack into assets/pets/pet_1/."
    )
    parser.add_argument(
        "--pet-id",
        default=PET_1_ID,
        help=f"Target pet directory under assets/pets/ (default: {PET_1_ID}).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run strict asset integrity verification immediately after generation.",
    )
    args = parser.parse_args(argv)

    pet_dir = generate_pet_1(pet_id=args.pet_id)
    rel_dir = pet_dir.relative_to(_PROJECT_ROOT) if pet_dir.is_relative_to(_PROJECT_ROOT) else pet_dir
    print(f"[OK] Restored previous 6-state pet assets in '{rel_dir}'.")

    if args.verify:
        from verify_assets import verify_pet_assets

        report = verify_pet_assets(pet_id=args.pet_id, strict_pixel_art=True)
        report.print_summary(_PROJECT_ROOT)
        return 0 if report.ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
