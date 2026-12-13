"""Multi-pet asset discovery, Copy-on-Write promotion, and atomic pack persistence.

Scans both writable external (`<app_dir>/assets/pets`) and read-only bundled
(`<bundle_dir>/assets/pets`) directories, merging them with external-over-bundled
priority while safely skipping corrupted entries. Supports writing complete custom
pet packs and adding/updating individual custom actions via Copy-on-Write.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import tempfile
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from PySide6.QtGui import QImage, QPixmap

from src.asset_loader import AssetLoader, AssetLoadError, PetAssetPack, validate_manifest_dict
from src.asset_protocol import (
    DEFAULT_PET_ID,
    MANIFEST_FILENAME,
    V2_SCHEMA_VERSION,
    format_frame_filename,
    get_app_dir,
    get_bundle_dir,
    is_valid_identifier,
    list_state_frame_paths,
)


@dataclass(frozen=True)
class PetSummary:
    """Lightweight metadata summary for a discovered valid pet asset pack."""

    pet_id: str
    name: str
    source: str  # "external" or "bundled"
    states: tuple[str, ...]
    pet_dir: Path
    description: str = ""
    schema_version: str = "1.0"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    """Build a single PNG chunk with length header and CRC32 trailer."""
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _write_rgba_bytes_as_png(
    target_path: Path,
    width: int,
    height: int,
    rgba_bytes: bytes,
) -> None:
    """Encode raw top-down RGBA bytes into a standard lossless 8-bit RGBA PNG file."""
    expected_len = width * height * 4
    if len(rgba_bytes) != expected_len:
        raise ValueError(
            f"RGBA buffer length mismatch: expected {expected_len} bytes for "
            f"{width}x{height}, got {len(rgba_bytes)}."
        )

    stride = width * 4
    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0)  # Filter type 0 (None)
        row_start = y * stride
        scanlines.extend(rgba_bytes[row_start : row_start + stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(scanlines), level=9)
    png_data = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    target_path.write_bytes(png_data)


def _save_frame_as_rgba_png(
    frame: Any,
    target_path: Path,
    expected_size: tuple[int, int],
) -> None:
    """Validate and write a single RGBA frame (`QImage`, `QPixmap`, PIL Image, or raw bytes)."""
    exp_w, exp_h = expected_size

    if isinstance(frame, QPixmap):
        if frame.isNull():
            raise ValueError(f"Frame for {target_path.name} is a null QPixmap.")
        frame = frame.toImage()

    if isinstance(frame, QImage):
        if frame.isNull():
            raise ValueError(f"Frame for {target_path.name} is a null QImage.")
        if (frame.width(), frame.height()) != expected_size:
            raise ValueError(
                f"Frame {target_path.name} size {(frame.width(), frame.height())} "
                f"does not match expected {expected_size}."
            )
        rgba_img = frame.convertToFormat(QImage.Format.Format_RGBA8888)
        if not rgba_img.save(str(target_path), "PNG"):
            raise OSError(f"Failed to save QImage PNG to {target_path}.")
        return

    # Duck-typed Pillow Image (avoids mandatory Pillow import in frozen runtime)
    if hasattr(frame, "convert") and hasattr(frame, "size") and hasattr(frame, "save"):
        if tuple(frame.size) != expected_size:
            raise ValueError(
                f"Frame {target_path.name} size {tuple(frame.size)} "
                f"does not match expected {expected_size}."
            )
        rgba_pil = frame.convert("RGBA")
        rgba_pil.save(target_path, format="PNG")
        return

    if isinstance(frame, (bytes, bytearray, memoryview)):
        _write_rgba_bytes_as_png(target_path, exp_w, exp_h, bytes(frame))
        return

    raise TypeError(
        f"Unsupported frame type for {target_path.name}: {type(frame).__name__}. "
        "Expected QImage, QPixmap, PIL.Image, or raw RGBA bytes."
    )


def _write_json_atomically(target_path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write UTF-8 (no BOM) formatted JSON to `target_path`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=".manifest_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _replace_directory_atomically(staged_dir: Path, target_dir: Path) -> None:
    """Replace `target_dir` with `staged_dir`, rolling back if replacement fails."""
    backup_dir: Path | None = None
    try:
        if target_dir.exists():
            backup_dir = target_dir.parent / f".backup_{target_dir.name}_{uuid.uuid4().hex[:8]}"
            os.replace(target_dir, backup_dir)

        os.replace(staged_dir, target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            try:
                os.replace(backup_dir, target_dir)
            except OSError:
                pass
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


class PetRegistry:
    """Discovers multi-pet asset packs and safely writes external packs & custom actions."""

    def __init__(
        self,
        app_dir: Path | None = None,
        bundle_dir: Path | None = None,
    ) -> None:
        self._app_dir_override: Path | None = Path(app_dir).resolve() if app_dir is not None else None
        self._bundle_dir_override: Path | None = (
            Path(bundle_dir).resolve() if bundle_dir is not None else None
        )

    @property
    def app_dir(self) -> Path:
        """Return the writable application root directory."""
        if self._app_dir_override is not None:
            return self._app_dir_override
        return get_app_dir()

    @property
    def bundle_dir(self) -> Path:
        """Return the read-only bundled resource root directory."""
        if self._bundle_dir_override is not None:
            return self._bundle_dir_override
        return get_bundle_dir()

    @property
    def external_pets_dir(self) -> Path:
        """Return the writable external pets directory (`<app_dir>/assets/pets`)."""
        return self.app_dir / "assets" / "pets"

    @property
    def bundled_pets_dir(self) -> Path:
        """Return the bundled fallback pets directory (`<bundle_dir>/assets/pets`)."""
        return self.bundle_dir / "assets" / "pets"

    def resolve_pet_dir(self, pet_id: str) -> Path:
        """Resolve `pet_id` directory with external-over-bundled priority."""
        if not is_valid_identifier(pet_id):
            raise ValueError(f"Invalid pet_id: {pet_id!r}")

        external_dir = self.external_pets_dir / pet_id
        if external_dir.is_dir():
            return external_dir

        bundled_dir = self.bundled_pets_dir / pet_id
        if bundled_dir.is_dir():
            return bundled_dir

        return external_dir

    def load_pet(self, pet_id: str) -> PetAssetPack:
        """Load `pet_id` via `AssetLoader` using this registry's directory roots."""
        try:
            pet_dir = self.resolve_pet_dir(pet_id)
        except ValueError as exc:
            raise AssetLoadError(f"Invalid pet identifier {pet_id!r}: {exc}") from exc
        return AssetLoader.load_from_dir(pet_dir, pet_id=pet_id)

    def _inspect_pet_dir(
        self,
        pet_id: str,
        pet_dir: Path,
        source: str,
    ) -> PetSummary | None:
        """Validate a candidate pet directory without crashing on malformed packs."""
        if not is_valid_identifier(pet_id) or not pet_dir.is_dir():
            return None

        manifest_path = pet_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            return None

        try:
            raw_text = manifest_path.read_text(encoding="utf-8-sig")
            manifest_data = json.loads(raw_text)
            (
                schema_version,
                pet_name,
                pet_description,
                _frame_size,
                _default_state,
                states_cfg,
            ) = validate_manifest_dict(
                pet_id=pet_id,
                manifest_data=manifest_data,
                source_desc=str(manifest_path),
            )
        except (OSError, json.JSONDecodeError, AssetLoadError):
            return None

        # Confirm each declared state directory exists and has at least one frame
        for state_name in states_cfg.keys():
            state_dir = pet_dir / state_name
            if not state_dir.is_dir() or not list_state_frame_paths(state_dir):
                return None

        return PetSummary(
            pet_id=pet_id,
            name=pet_name,
            source=source,
            states=tuple(states_cfg.keys()),
            pet_dir=pet_dir.resolve(),
            description=pet_description,
            schema_version=schema_version,
        )

    def list_pets(self) -> list[PetSummary]:
        """Scan bundled and external pet packs, merging with external overriding bundled.

        Corrupted or incomplete subdirectories are skipped gracefully.
        Returns results sorted with `default` first, then alphabetically by `pet_id`.
        """
        discovered: dict[str, PetSummary] = {}

        ext_root = self.external_pets_dir
        bnd_root = self.bundled_pets_dir
        same_root = ext_root.resolve() == bnd_root.resolve()

        if not same_root and bnd_root.is_dir():
            for entry in sorted(bnd_root.iterdir(), key=lambda p: p.name):
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                summary = self._inspect_pet_dir(entry.name, entry, source="bundled")
                if summary is not None:
                    discovered[summary.pet_id] = summary

        if ext_root.is_dir():
            for entry in sorted(ext_root.iterdir(), key=lambda p: p.name):
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                summary = self._inspect_pet_dir(entry.name, entry, source="external")
                if summary is not None:
                    discovered[summary.pet_id] = summary

        return sorted(
            discovered.values(),
            key=lambda item: (0 if item.pet_id == DEFAULT_PET_ID else 1, item.pet_id),
        )

    def ensure_writable_pet_dir(self, pet_id: str) -> Path:
        """Ensure `pet_id` exists in the writable external pets directory (Copy-on-Write).

        If `pet_id` currently exists only in the read-only bundled directory, it is
        copied intact into `<app_dir>/assets/pets/<pet_id>/` without modifying the bundle.
        """
        if not is_valid_identifier(pet_id):
            raise ValueError(f"Invalid pet_id: {pet_id!r}")

        ext_dir = self.external_pets_dir / pet_id
        if ext_dir.is_dir():
            return ext_dir

        self.external_pets_dir.mkdir(parents=True, exist_ok=True)
        bundled_dir = self.bundled_pets_dir / pet_id
        if bundled_dir.is_dir() and bundled_dir.resolve() != ext_dir.resolve():
            staged_copy = self.external_pets_dir / f".cow_{pet_id}_{uuid.uuid4().hex[:8]}"
            try:
                shutil.copytree(bundled_dir, staged_copy)
                os.replace(staged_copy, ext_dir)
            except Exception:
                if staged_copy.exists():
                    shutil.rmtree(staged_copy, ignore_errors=True)
                raise
            return ext_dir

        ext_dir.mkdir(parents=True, exist_ok=True)
        return ext_dir

    def save_pet_pack(
        self,
        pet_id: str,
        manifest_data: Mapping[str, Any],
        state_frames_rgba: Mapping[str, Sequence[Any]],
    ) -> Path:
        """Validate and atomically write a full pet pack to `<app_dir>/assets/pets/<pet_id>/`.

        Stale frames are removed automatically, and any validation failure aborts
        without corrupting a pre-existing valid pet pack.
        """
        if not is_valid_identifier(pet_id):
            raise ValueError(f"Invalid pet_id: {pet_id!r}")

        manifest_copy: dict[str, Any] = dict(manifest_data)
        if "schema_version" not in manifest_copy:
            manifest_copy["schema_version"] = V2_SCHEMA_VERSION

        (
            schema_version,
            pet_name,
            pet_description,
            frame_size,
            default_state,
            normalized_states,
        ) = validate_manifest_dict(
            pet_id=pet_id,
            manifest_data=manifest_copy,
            source_desc="save_pet_pack",
        )

        # Validate every declared state name and frame sequence before staging
        for state_name in normalized_states.keys():
            if not is_valid_identifier(state_name):
                raise ValueError(f"Invalid state identifier: {state_name!r}")
            frames = state_frames_rgba.get(state_name)
            if not frames:
                raise ValueError(
                    f"State '{state_name}' for pet '{pet_id}' has no frames provided."
                )

        final_manifest: dict[str, Any] = {
            "schema_version": schema_version,
            "name": pet_name,
            "description": pet_description,
            "frame_size": [frame_size[0], frame_size[1]],
            "default_state": default_state,
            "states": normalized_states,
        }

        self.external_pets_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.external_pets_dir / pet_id
        staged_dir = self.external_pets_dir / f".staging_{pet_id}_{uuid.uuid4().hex[:8]}"

        try:
            staged_dir.mkdir(parents=True, exist_ok=True)
            for state_name in normalized_states.keys():
                state_dir = staged_dir / state_name
                state_dir.mkdir(parents=True, exist_ok=True)
                for idx, frame in enumerate(state_frames_rgba[state_name]):
                    frame_path = state_dir / format_frame_filename(idx)
                    _save_frame_as_rgba_png(frame, frame_path, expected_size=frame_size)

            _write_json_atomically(staged_dir / MANIFEST_FILENAME, final_manifest)
            _replace_directory_atomically(staged_dir, target_dir)
        except Exception:
            if staged_dir.exists():
                shutil.rmtree(staged_dir, ignore_errors=True)
            raise

        return target_dir

    def upsert_custom_action(
        self,
        pet_id: str,
        state_name: str,
        state_meta: Mapping[str, Any],
        frames_rgba: Sequence[Any],
    ) -> Path:
        """Add or update a single custom action for `pet_id` using Copy-on-Write.

        Automatically promotes bundled pets to writable `<app_dir>/assets/pets/<pet_id>/`
        without modifying the read-only bundle, writes `frame_00.png..` cleanly, and
        atomically updates `manifest.json`.
        """
        if not is_valid_identifier(pet_id):
            raise ValueError(f"Invalid pet_id: {pet_id!r}")
        if not is_valid_identifier(state_name):
            raise ValueError(f"Invalid state_name: {state_name!r}")
        if not frames_rgba:
            raise ValueError(f"Action '{state_name}' requires at least 1 frame.")
        if not isinstance(state_meta, Mapping):
            raise ValueError("state_meta must be a mapping.")

        # Ensure target pet exists in writable external directory (Copy-on-Write if bundled)
        source_dir = self.resolve_pet_dir(pet_id)
        if not source_dir.is_dir() or not (source_dir / MANIFEST_FILENAME).is_file():
            raise AssetLoadError(
                f"Cannot upsert action '{state_name}': pet '{pet_id}' does not exist."
            )

        # Read and validate existing manifest BEFORE promoting or touching disk
        try:
            existing_raw = json.loads(
                (source_dir / MANIFEST_FILENAME).read_text(encoding="utf-8-sig")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise AssetLoadError(
                f"Cannot upsert action '{state_name}': failed reading manifest for '{pet_id}': {exc}"
            ) from exc

        if not isinstance(existing_raw, dict):
            raise AssetLoadError(f"Manifest for pet '{pet_id}' must be a JSON object.")

        candidate_manifest: dict[str, Any] = dict(existing_raw)
        candidate_manifest["schema_version"] = V2_SCHEMA_VERSION
        existing_states = existing_raw.get("states")
        if not isinstance(existing_states, dict):
            raise AssetLoadError(f"Manifest for pet '{pet_id}' has invalid 'states' field.")

        merged_states = dict(existing_states)
        merged_states[state_name] = dict(state_meta)
        candidate_manifest["states"] = merged_states

        (
            schema_version,
            pet_name,
            pet_description,
            frame_size,
            default_state,
            normalized_states,
        ) = validate_manifest_dict(
            pet_id=pet_id,
            manifest_data=candidate_manifest,
            source_desc=f"upsert_custom_action({pet_id}/{state_name})",
        )

        # Promote bundled pet to writable external dir only after manifest validation passes
        pet_dir = self.ensure_writable_pet_dir(pet_id)
        target_state_dir = pet_dir / state_name
        staged_state_dir = pet_dir / f".staging_state_{state_name}_{uuid.uuid4().hex[:8]}"

        final_manifest: dict[str, Any] = {
            "schema_version": schema_version,
            "name": pet_name,
            "description": pet_description,
            "frame_size": [frame_size[0], frame_size[1]],
            "default_state": default_state,
            "states": normalized_states,
        }

        try:
            staged_state_dir.mkdir(parents=True, exist_ok=True)
            for idx, frame in enumerate(frames_rgba):
                frame_path = staged_state_dir / format_frame_filename(idx)
                _save_frame_as_rgba_png(frame, frame_path, expected_size=frame_size)

            _replace_directory_atomically(staged_state_dir, target_state_dir)
            _write_json_atomically(pet_dir / MANIFEST_FILENAME, final_manifest)
        except Exception:
            if staged_state_dir.exists():
                shutil.rmtree(staged_state_dir, ignore_errors=True)
            raise

        return target_state_dir
