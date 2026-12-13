"""External pixel pet asset loader for the PySide6 runtime (V1 & V2 compatible).

Reuses directory layout constants and path helpers from `src.asset_protocol`,
validates `manifest.json` (supporting both schema 1.0 and 2.0 optional metadata),
and loads each animation state's PNG frames into unscaled `QPixmap` objects.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QImage, QPixmap

from src.asset_protocol import (
    DEFAULT_MOTION_MODE,
    DEFAULT_MOVE_SPEED_PX_PER_SEC,
    DEFAULT_PET_ID,
    MANIFEST_FILENAME,
    MANIFEST_REQUIRED_STATE_KEYS,
    MANIFEST_REQUIRED_TOP_LEVEL_KEYS,
    MANIFEST_SCHEMA_VERSION,
    REQUIRED_STATES,
    SUPPORTED_SCHEMA_VERSIONS,
    VALID_MOTION_MODES,
    compute_headshot_crop_rect,
    list_state_frame_paths,
    resolve_default_state_label,
    resolve_pet_dir,
)


class AssetLoadError(Exception):
    """Raised when a pixel pet asset pack cannot be loaded or fails validation."""


@dataclass(frozen=True)
class StateAnimation:
    """Immutable animation data and behavior metadata for a single pet state."""

    name: str
    frames: tuple[QPixmap, ...]
    fps: float
    loop: bool
    next_state: str | None
    label: str = ""
    description: str = ""
    motion: str = DEFAULT_MOTION_MODE
    move_speed: float = 0.0

    def __post_init__(self) -> None:
        if not self.label:
            object.__setattr__(self, "label", resolve_default_state_label(self.name))

    @property
    def frame_count(self) -> int:
        """Return the number of frames in this state."""
        return len(self.frames)

    @property
    def frame_interval_ms(self) -> int:
        """Return the timer interval in milliseconds derived from `fps`."""
        return max(1, round(1000.0 / self.fps))


@dataclass(frozen=True)
class PetAssetPack:
    """Validated, in-memory pixel asset pack loaded from an external/bundled directory."""

    pet_id: str
    name: str
    frame_size: tuple[int, int]
    default_state: str
    states: dict[str, StateAnimation]
    pet_dir: Path
    description: str = ""
    schema_version: str = MANIFEST_SCHEMA_VERSION

    def get_state(self, state_name: str) -> StateAnimation:
        """Return the `StateAnimation` for `state_name`, raising KeyError if absent."""
        if state_name not in self.states:
            raise KeyError(
                f"Pet '{self.pet_id}' has no state named {state_name!r} "
                f"(available: {sorted(self.states.keys())})."
            )
        return self.states[state_name]


def _is_positive_number(value: object) -> bool:
    """Return True if `value` is a finite positive int or float (excluding bool)."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _is_non_negative_number(value: object) -> bool:
    """Return True if `value` is a finite non-negative int or float (excluding bool)."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def validate_manifest_dict(
    pet_id: str,
    manifest_data: object,
    *,
    source_desc: str = "manifest.json",
) -> tuple[str, str, str, tuple[int, int], str, dict[str, dict[str, Any]]]:
    """Validate V1/V2 manifest dictionary and normalize optional V2 defaults.

    Returns `(schema_version, pet_name, pet_description, frame_size, default_state, normalized_states)`.
    """
    if not isinstance(manifest_data, dict):
        raise AssetLoadError(
            f"Manifest root for pet '{pet_id}' ({source_desc}) must be a JSON object."
        )

    raw_schema = manifest_data.get("schema_version")
    if raw_schema is None:
        schema_version = MANIFEST_SCHEMA_VERSION
    elif isinstance(raw_schema, str) and raw_schema in SUPPORTED_SCHEMA_VERSIONS:
        schema_version = raw_schema
    else:
        raise AssetLoadError(
            f"Manifest for pet '{pet_id}' has unsupported 'schema_version': {raw_schema!r} "
            f"(supported: {SUPPORTED_SCHEMA_VERSIONS})."
        )

    for key in MANIFEST_REQUIRED_TOP_LEVEL_KEYS:
        if key not in manifest_data:
            raise AssetLoadError(
                f"Manifest for pet '{pet_id}' ({source_desc}) is missing required field '{key}'."
            )

    pet_name = manifest_data["name"]
    if not isinstance(pet_name, str) or not pet_name.strip():
        raise AssetLoadError(
            f"Manifest for pet '{pet_id}' field 'name' must be a non-empty string."
        )

    raw_pet_desc = manifest_data.get("description")
    if raw_pet_desc is None:
        pet_description = ""
    elif isinstance(raw_pet_desc, str):
        pet_description = raw_pet_desc
    else:
        raise AssetLoadError(
            f"Manifest for pet '{pet_id}' field 'description' must be a string, got {raw_pet_desc!r}."
        )

    size_val = manifest_data["frame_size"]
    if not (
        isinstance(size_val, (list, tuple))
        and len(size_val) == 2
        and all(
            isinstance(dim, int) and not isinstance(dim, bool) and dim > 0
            for dim in size_val
        )
    ):
        raise AssetLoadError(
            f"Manifest for pet '{pet_id}' field 'frame_size' must be a 2-element list "
            f"of positive integers, got {size_val!r}."
        )
    frame_size = (int(size_val[0]), int(size_val[1]))

    states_raw = manifest_data["states"]
    if not isinstance(states_raw, dict) or not states_raw:
        raise AssetLoadError(
            f"Manifest for pet '{pet_id}' field 'states' must be a non-empty JSON object."
        )

    for required_state in REQUIRED_STATES:
        if required_state not in states_raw:
            raise AssetLoadError(
                f"Manifest for pet '{pet_id}' is missing required state '{required_state}'."
            )

    default_state = manifest_data["default_state"]
    if not isinstance(default_state, str) or default_state not in states_raw:
        raise AssetLoadError(
            f"Manifest for pet '{pet_id}' field 'default_state' ({default_state!r}) "
            f"does not reference a declared state."
        )

    normalized_states: dict[str, dict[str, Any]] = {}
    for state_name, state_cfg in states_raw.items():
        if not isinstance(state_name, str) or not state_name.strip():
            raise AssetLoadError(
                f"Manifest for pet '{pet_id}' contains invalid state key: {state_name!r}."
            )
        if not isinstance(state_cfg, dict):
            raise AssetLoadError(
                f"Manifest for pet '{pet_id}' state '{state_name}' config must be a JSON object."
            )

        for req_key in MANIFEST_REQUIRED_STATE_KEYS:
            if req_key not in state_cfg:
                raise AssetLoadError(
                    f"Manifest for pet '{pet_id}' state '{state_name}' is missing "
                    f"required field '{req_key}'."
                )

        fps = state_cfg["fps"]
        if not _is_positive_number(fps):
            raise AssetLoadError(
                f"Manifest for pet '{pet_id}' state '{state_name}' field 'fps' "
                f"must be a positive number, got {fps!r}."
            )

        loop = state_cfg["loop"]
        if not isinstance(loop, bool):
            raise AssetLoadError(
                f"Manifest for pet '{pet_id}' state '{state_name}' field 'loop' "
                f"must be a boolean, got {loop!r}."
            )

        next_state = state_cfg["next_state"]
        if next_state is not None:
            if not isinstance(next_state, str) or next_state not in states_raw:
                raise AssetLoadError(
                    f"Manifest for pet '{pet_id}' state '{state_name}' field 'next_state' "
                    f"({next_state!r}) references a non-existent state."
                )

        # V2 optional fields with safe V1-compatible defaults
        raw_label = state_cfg.get("label")
        if raw_label is None:
            label = resolve_default_state_label(state_name)
        elif isinstance(raw_label, str):
            stripped = raw_label.strip()
            label = stripped if stripped else resolve_default_state_label(state_name)
        else:
            raise AssetLoadError(
                f"Manifest for pet '{pet_id}' state '{state_name}' field 'label' "
                f"must be a string, got {raw_label!r}."
            )

        raw_desc = state_cfg.get("description")
        if raw_desc is None:
            state_desc = ""
        elif isinstance(raw_desc, str):
            state_desc = raw_desc
        else:
            raise AssetLoadError(
                f"Manifest for pet '{pet_id}' state '{state_name}' field 'description' "
                f"must be a string, got {raw_desc!r}."
            )

        raw_motion = state_cfg.get("motion")
        if raw_motion is None:
            motion = DEFAULT_MOTION_MODE
        elif isinstance(raw_motion, str) and raw_motion in VALID_MOTION_MODES:
            motion = raw_motion
        else:
            raise AssetLoadError(
                f"Manifest for pet '{pet_id}' state '{state_name}' field 'motion' "
                f"must be one of {VALID_MOTION_MODES}, got {raw_motion!r}."
            )

        raw_speed = state_cfg.get("move_speed")
        if raw_speed is None:
            move_speed = 0.0 if motion == DEFAULT_MOTION_MODE else DEFAULT_MOVE_SPEED_PX_PER_SEC
        elif _is_non_negative_number(raw_speed):
            move_speed = float(raw_speed)
        else:
            raise AssetLoadError(
                f"Manifest for pet '{pet_id}' state '{state_name}' field 'move_speed' "
                f"must be a non-negative number, got {raw_speed!r}."
            )

        normalized_states[state_name] = {
            "fps": float(fps),
            "loop": loop,
            "next_state": next_state,
            "label": label,
            "description": state_desc,
            "motion": motion,
            "move_speed": move_speed,
        }

    return (
        schema_version,
        pet_name,
        pet_description,
        frame_size,
        default_state,
        normalized_states,
    )


class AssetLoader:
    """Loads and validates external or bundled pixel pet asset packs according to protocol."""

    @staticmethod
    def load(pet_id: str = DEFAULT_PET_ID) -> PetAssetPack:
        """Load a pet asset pack using external-first, bundled-fallback resolution."""
        try:
            pet_dir = resolve_pet_dir(pet_id)
        except ValueError as exc:
            raise AssetLoadError(f"Invalid pet identifier {pet_id!r}: {exc}") from exc

        manifest_path = pet_dir / MANIFEST_FILENAME
        return AssetLoader._load_from_paths(
            pet_id=pet_id,
            pet_dir=pet_dir,
            manifest_path=manifest_path,
        )

    @staticmethod
    def load_from_dir(pet_dir: Path, pet_id: str | None = None) -> PetAssetPack:
        """Load a pet asset pack from an arbitrary directory following the protocol."""
        resolved_dir = Path(pet_dir).resolve()
        effective_pet_id = pet_id if pet_id is not None else resolved_dir.name
        manifest_path = resolved_dir / MANIFEST_FILENAME
        return AssetLoader._load_from_paths(
            pet_id=effective_pet_id,
            pet_dir=resolved_dir,
            manifest_path=manifest_path,
        )

    @classmethod
    def _load_from_paths(
        cls,
        pet_id: str,
        pet_dir: Path,
        manifest_path: Path,
    ) -> PetAssetPack:
        """Read, validate, and materialize a pet asset pack from disk."""
        if not pet_dir.is_dir():
            raise AssetLoadError(
                f"Pet '{pet_id}' directory does not exist: {pet_dir}"
            )

        if not manifest_path.is_file():
            raise AssetLoadError(
                f"Pet '{pet_id}' is missing manifest file: {manifest_path}"
            )

        manifest_data = cls._read_manifest_json(pet_id=pet_id, manifest_path=manifest_path)
        (
            schema_version,
            pet_name,
            pet_description,
            frame_size,
            default_state,
            states_cfg,
        ) = validate_manifest_dict(
            pet_id=pet_id,
            manifest_data=manifest_data,
            source_desc=str(manifest_path),
        )

        loaded_states: dict[str, StateAnimation] = {}
        for state_name, state_cfg in states_cfg.items():
            state_dir = pet_dir / state_name
            frames = cls._load_state_frames(
                pet_id=pet_id,
                state_name=state_name,
                state_dir=state_dir,
                expected_size=frame_size,
            )
            loaded_states[state_name] = StateAnimation(
                name=state_name,
                frames=tuple(frames),
                fps=float(state_cfg["fps"]),
                loop=bool(state_cfg["loop"]),
                next_state=state_cfg["next_state"],
                label=str(state_cfg["label"]),
                description=str(state_cfg["description"]),
                motion=str(state_cfg["motion"]),
                move_speed=float(state_cfg["move_speed"]),
            )

        return PetAssetPack(
            pet_id=pet_id,
            name=pet_name,
            frame_size=frame_size,
            default_state=default_state,
            states=loaded_states,
            pet_dir=pet_dir,
            description=pet_description,
            schema_version=schema_version,
        )

    @staticmethod
    def _read_manifest_json(pet_id: str, manifest_path: Path) -> dict[str, Any]:
        """Parse `manifest.json` (UTF-8 with or without BOM) and assert JSON object root."""
        try:
            raw_text = manifest_path.read_text(encoding="utf-8-sig")
            parsed = json.loads(raw_text)
        except OSError as exc:
            raise AssetLoadError(
                f"Failed to read manifest for pet '{pet_id}' at {manifest_path}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise AssetLoadError(
                f"Malformed JSON in manifest for pet '{pet_id}' at {manifest_path}: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise AssetLoadError(
                f"Manifest root for pet '{pet_id}' ({manifest_path}) must be a JSON object."
            )
        return parsed

    @staticmethod
    def _load_state_frames(
        pet_id: str,
        state_name: str,
        state_dir: Path,
        expected_size: tuple[int, int],
    ) -> list[QPixmap]:
        """Load all protocol PNG frames in `state_dir` into unscaled `QPixmap`s."""
        if not state_dir.is_dir():
            raise AssetLoadError(
                f"Pet '{pet_id}' state '{state_name}' directory does not exist: {state_dir}"
            )

        frame_paths = list_state_frame_paths(state_dir)
        if not frame_paths:
            raise AssetLoadError(
                f"Pet '{pet_id}' state '{state_name}' contains no protocol PNG frames "
                f"('frame_XX.png') in {state_dir}"
            )

        pixmaps: list[QPixmap] = []
        for frame_path in frame_paths:
            image = QImage(str(frame_path))
            if image.isNull():
                raise AssetLoadError(
                    f"Pet '{pet_id}' state '{state_name}' failed to decode PNG frame: {frame_path}"
                )

            actual_size = (image.width(), image.height())
            if actual_size != expected_size:
                raise AssetLoadError(
                    f"Pet '{pet_id}' state '{state_name}' frame '{frame_path.name}' "
                    f"has size {actual_size}, expected {expected_size}."
                )

            pixmap = QPixmap.fromImage(image)
            if pixmap.isNull():
                raise AssetLoadError(
                    f"Pet '{pet_id}' state '{state_name}' failed to convert frame "
                    f"'{frame_path.name}' into QPixmap (ensure QApplication is initialized)."
                )
            pixmaps.append(pixmap)

        return pixmaps


def _extract_headshot_pixmap(base_pixmap: QPixmap) -> QPixmap:
    """Crop `base_pixmap` tightly around the character's close-up headshot for crisp icons."""
    if base_pixmap.isNull():
        return base_pixmap
    img = base_pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    min_x, min_y = w, h
    max_x, max_y = -1, -1
    for y in range(h):
        for x in range(w):
            if img.pixelColor(x, y).alpha() > 0:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if max_x < min_x or max_y < min_y:
        return base_pixmap
    x0, y0, x1, y1 = compute_headshot_crop_rect((min_x, min_y, max_x + 1, max_y + 1), w, h)
    return QPixmap.fromImage(img.copy(x0, y0, max(1, x1 - x0), max(1, y1 - y0)))


def build_pet_icon(pet_pack: PetAssetPack) -> QIcon:
    """Create a crisp multi-size `QIcon` close-up avatar from the default state's first frame."""
    default_anim = pet_pack.get_state(pet_pack.default_state)
    avatar_pixmap: QPixmap = _extract_headshot_pixmap(default_anim.frames[0])
    icon = QIcon()
    for target_px in (16, 32, 48, 64):
        scaled = avatar_pixmap.scaled(
            target_px,
            target_px,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        icon.addPixmap(scaled)
    return icon


def load_pet_assets(pet_id: str = DEFAULT_PET_ID) -> PetAssetPack:
    """Convenience wrapper around `AssetLoader.load`."""
    return AssetLoader.load(pet_id=pet_id)
