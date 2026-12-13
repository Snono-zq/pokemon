"""External pixel pet asset directory protocol constants and path helpers.

This module defines the shared layout contract between the asset generation/validation
scripts (Phase 1), the PySide6 desktop runtime (Phases 2-3), PyInstaller frozen
executables (Phase 4), and V2 custom action metadata & multi-pet registries.
It deliberately depends only on the Python standard library.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Dynamic directory roots (resolved relative to this module, never hardcoded)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
ASSETS_DIR: Final[Path] = PROJECT_ROOT / "assets"
PETS_DIR: Final[Path] = ASSETS_DIR / "pets"

# ---------------------------------------------------------------------------
# Asset protocol constants (V1 + V2 backward-compatible)
# ---------------------------------------------------------------------------
MANIFEST_SCHEMA_VERSION: Final[str] = "1.0"
V2_SCHEMA_VERSION: Final[str] = "2.0"
SUPPORTED_SCHEMA_VERSIONS: Final[tuple[str, ...]] = (
    MANIFEST_SCHEMA_VERSION,
    V2_SCHEMA_VERSION,
)
MANIFEST_FILENAME: Final[str] = "manifest.json"

DEFAULT_PET_ID: Final[str] = "default"
DEFAULT_FRAME_SIZE: Final[tuple[int, int]] = (72, 72)
DEFAULT_STATE: Final[str] = "idle"
REQUIRED_STATES: Final[tuple[str, ...]] = ("idle", "interact", "sleep")

BUILTIN_STATE_LABELS: Final[dict[str, str]] = {
    "idle": "待机",
    "interact": "互动",
    "sleep": "睡觉",
}

VALID_MOTION_MODES: Final[tuple[str, ...]] = (
    "none",
    "walk_left",
    "walk_right",
    "patrol",
)
DEFAULT_MOTION_MODE: Final[str] = "none"
DEFAULT_MOVE_SPEED_PX_PER_SEC: Final[float] = 48.0

MIN_FRAMES_PER_STATE: Final[int] = 4
RECOMMENDED_MAX_FRAMES_PER_STATE: Final[int] = 6

FRAME_FILENAME_PATTERN: Final[str] = "frame_{index:02d}.png"
FRAME_FILENAME_REGEX: Final[re.Pattern[str]] = re.compile(r"^frame_(\d{2})\.png$")
REQUIRED_IMAGE_MODE: Final[str] = "RGBA"

# Manifest schema required keys
MANIFEST_REQUIRED_TOP_LEVEL_KEYS: Final[tuple[str, ...]] = (
    "name",
    "frame_size",
    "default_state",
    "states",
)
MANIFEST_REQUIRED_STATE_KEYS: Final[tuple[str, ...]] = (
    "fps",
    "loop",
    "next_state",
)

# Safe Windows filesystem identifier validation
_IDENTIFIER_REGEX: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_WINDOWS_RESERVED_NAMES: Final[frozenset[str]] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


# ---------------------------------------------------------------------------
# Identifier & V2 metadata helper functions
# ---------------------------------------------------------------------------
def is_valid_identifier(value: object) -> bool:
    """Return True if `value` is a safe, Windows-compatible pet/state identifier."""
    if not isinstance(value, str):
        return False
    if _IDENTIFIER_REGEX.match(value) is None:
        return False
    if value.lower() in _WINDOWS_RESERVED_NAMES:
        return False
    return True


def slugify_identifier(raw_text: str, fallback: str = "custom") -> str:
    """Normalize arbitrary user text into a safe Windows-compatible identifier."""
    safe_fallback = fallback if is_valid_identifier(fallback) else "custom"
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_text.strip().lower())
    cleaned = re.sub(r"[_-]{2,}", "_", cleaned).strip("_-")
    if not cleaned:
        return safe_fallback

    if not cleaned[0].isalnum():
        cleaned = f"{safe_fallback}_{cleaned}".strip("_-")
    cleaned = cleaned[:64].rstrip("_-")

    if not cleaned or cleaned.lower() in _WINDOWS_RESERVED_NAMES:
        candidate = f"{safe_fallback}_{cleaned}" if cleaned else safe_fallback
        cleaned = candidate[:64].rstrip("_-")

    return cleaned if is_valid_identifier(cleaned) else safe_fallback


def resolve_default_state_label(state_name: str) -> str:
    """Return the default friendly display label for `state_name`."""
    return BUILTIN_STATE_LABELS.get(state_name, state_name)


# ---------------------------------------------------------------------------
# Runtime environment & path helper functions (dev vs PyInstaller frozen mode)
# ---------------------------------------------------------------------------
def is_frozen() -> bool:
    """Return True when running inside a PyInstaller-frozen executable."""
    return bool(getattr(sys, "frozen", False))


def get_project_root() -> Path:
    """Return the resolved source project root directory (`pixel_desktop_pet/`)."""
    return PROJECT_ROOT


def get_app_dir() -> Path:
    """Return the writable application directory.

    - Windows frozen (`.exe`): directory containing the executable (`Path(sys.executable).parent`),
      used for persistent `user_config.json` and external override assets.
    - macOS frozen (`.app` bundle): `~/Library/Application Support/<AppName>` so config
      remains writable even when the `.app` lives under `/Applications` or App Translocation.
    - Development (source): `PROJECT_ROOT`.
    """
    if is_frozen():
        exe_path = Path(sys.executable).resolve()
        exe_dir = exe_path.parent
        if (
            sys.platform == "darwin"
            and exe_dir.name == "MacOS"
            and exe_dir.parent.name == "Contents"
            and exe_dir.parent.parent.suffix == ".app"
        ):
            app_name = exe_dir.parent.parent.stem or exe_path.stem
            return Path.home() / "Library" / "Application Support" / app_name
        return exe_dir
    return PROJECT_ROOT


def get_bundle_dir() -> Path:
    """Return the read-only bundled resource root directory.

    - Frozen (`.exe`): PyInstaller extraction root (`sys._MEIPASS`, or `get_app_dir()`).
    - Development (source): `PROJECT_ROOT`.
    """
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return get_app_dir()
    return PROJECT_ROOT


def get_external_pets_dir() -> Path:
    """Return the writable external pets directory (`<app_dir>/assets/pets`)."""
    return get_app_dir() / "assets" / "pets"


def get_bundled_pets_dir() -> Path:
    """Return the bundled fallback pets directory (`<bundle_dir>/assets/pets`)."""
    return get_bundle_dir() / "assets" / "pets"


def get_pets_dir() -> Path:
    """Return the root directory containing external pet asset packs."""
    return get_external_pets_dir()


def _validate_path_segment(name: str, field_name: str) -> None:
    """Reject empty or traversal-like path segment names."""
    if not name or "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError(f"Invalid {field_name}: {name!r}")


def resolve_pet_dir(pet_id: str = DEFAULT_PET_ID) -> Path:
    """Resolve the active directory for `pet_id` using external-first, bundled-fallback.

    Lookup order:
    1. External writable directory `<app_dir>/assets/pets/<pet_id>` (if it exists).
    2. Bundled read-only directory `<bundle_dir>/assets/pets/<pet_id>` (if it exists).
    3. Otherwise returns the expected external path for clear diagnostics.
    """
    _validate_path_segment(pet_id, "pet_id")
    external_dir = get_external_pets_dir() / pet_id
    if external_dir.is_dir():
        return external_dir

    bundled_dir = get_bundled_pets_dir() / pet_id
    if bundled_dir.is_dir():
        return bundled_dir

    return external_dir


def get_pet_dir(pet_id: str = DEFAULT_PET_ID) -> Path:
    """Return the resolved asset pack directory for `pet_id`."""
    return resolve_pet_dir(pet_id)


def get_manifest_path(pet_id: str = DEFAULT_PET_ID) -> Path:
    """Return the `manifest.json` path for the given pet identifier."""
    return get_pet_dir(pet_id) / MANIFEST_FILENAME


def get_state_dir(state_name: str, pet_id: str = DEFAULT_PET_ID) -> Path:
    """Return the frame directory for a given animation state."""
    _validate_path_segment(state_name, "state_name")
    return get_pet_dir(pet_id) / state_name


def format_frame_filename(index: int) -> str:
    """Format a zero-based frame index into the protocol PNG filename."""
    if index < 0 or index > 99:
        raise ValueError(f"Frame index must be between 0 and 99, got {index}")
    return FRAME_FILENAME_PATTERN.format(index=index)


def get_frame_path(state_name: str, index: int, pet_id: str = DEFAULT_PET_ID) -> Path:
    """Return the full path to a numbered PNG frame for a given pet state."""
    return get_state_dir(state_name, pet_id) / format_frame_filename(index)


def parse_frame_index(filename: str) -> int | None:
    """Extract the zero-based frame index if filename matches `frame_XX.png`."""
    match = FRAME_FILENAME_REGEX.match(filename)
    if match is None:
        return None
    return int(match.group(1))


def compute_headshot_crop_rect(
    opaque_bbox: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """Compute a crisp square close-up headshot crop `(x0, y0, x1, y1)` from `opaque_bbox`.

    Centers tightly on the character's head, glasses, face, and collar so icons remain
    large and immediately legible at small desktop (32x32) and tray (16x16) sizes.
    For tiny synthetic sprites (< 16px), returns a tight square framing the entire subject.
    """
    bx0, by0, bx1, by1 = opaque_bbox
    bw = max(1, bx1 - bx0)
    bh = max(1, by1 - by0)

    if bw < 16 or bh < 16:
        side = max(bw, bh)
        cx = (bx0 + bx1) // 2
        cy = (by0 + by1) // 2
        x0 = max(0, min(cx - side // 2, max(0, image_width - side)))
        y0 = max(0, min(cy - side // 2, max(0, image_height - side)))
        return (x0, y0, min(image_width, x0 + side), min(image_height, y0 + side))

    side = max(16, min(image_width, image_height, round(min(bw, bh) * 0.78)))
    # Anchor right side to the character's face/front hair edge so side-facing buns never
    # push the eyes off-center, and start just below the crown to showcase glasses & smile.
    x1 = min(image_width, bx1)
    x0 = max(0, x1 - side)
    x1 = min(image_width, x0 + side)

    y0 = max(0, by0 + round(bh * 0.03))
    y1 = min(image_height, y0 + side)
    y0 = max(0, y1 - side)
    return (x0, y0, x1, y1)


def list_state_frame_paths(state_dir: Path) -> list[Path]:
    """Return protocol-compliant frame paths inside `state_dir`, sorted by index."""
    if not state_dir.is_dir():
        return []
    indexed_frames: list[tuple[int, Path]] = []
    for entry in state_dir.iterdir():
        if not entry.is_file():
            continue
        frame_index = parse_frame_index(entry.name)
        if frame_index is not None:
            indexed_frames.append((frame_index, entry))
    indexed_frames.sort(key=lambda item: item[0])
    return [path for _, path in indexed_frames]
