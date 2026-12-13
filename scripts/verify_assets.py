"""Lightweight asset integrity verifier for Pixel Desktop Pet asset packs.

Validates a pet directory against the external asset protocol defined in
`src/asset_protocol.py`:
1. `manifest.json` exists, parses as valid JSON, and contains all required fields.
2. Every required/declared state directory exists and contains at least 4 sequentially
   numbered PNG frames (`frame_00.png`, `frame_01.png`, ...).
3. Every PNG frame is valid RGBA, matches `manifest.json`'s `frame_size`, has
   transparent background pixels (Alpha=0), and is non-blank (contains visible pixels).
4. Optionally enforces strict pixel-art crispness (binary alpha {0, 255} and
   transparent outer canvas border).

Usage:
    python scripts/verify_assets.py
    python scripts/verify_assets.py --pet-id default --strict-pixel-art
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Sequence

from PIL import Image, UnidentifiedImageError

# Ensure project root is importable regardless of current working directory.
_PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.asset_protocol import (  # noqa: E402
    DEFAULT_PET_ID,
    MANIFEST_REQUIRED_STATE_KEYS,
    MANIFEST_REQUIRED_TOP_LEVEL_KEYS,
    MIN_FRAMES_PER_STATE,
    REQUIRED_IMAGE_MODE,
    REQUIRED_STATES,
    format_frame_filename,
    get_manifest_path,
    get_pet_dir,
    parse_frame_index,
)


@dataclass
class StateCheckSummary:
    """Verification summary for a single animation state."""

    state_name: str
    frame_count: int = 0
    fps: float | int = 0
    loop: bool = False
    next_state: str | None = None
    binary_alpha_only: bool = True
    transparent_border: bool = True


@dataclass
class VerificationReport:
    """Structured result returned by `verify_pet_assets`."""

    pet_id: str
    pet_dir: Path
    manifest_path: Path
    pet_name: str | None = None
    frame_size: tuple[int, int] | None = None
    default_state: str | None = None
    states: list[StateCheckSummary] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Return True if verification produced zero errors."""
        return len(self.errors) == 0

    def print_summary(self, project_root: Path = _PROJECT_ROOT) -> None:
        """Print a concise, human-readable verification report."""
        rel_dir = (
            self.pet_dir.relative_to(project_root)
            if self.pet_dir.is_relative_to(project_root)
            else self.pet_dir
        )
        status = "PASS" if self.ok else "FAIL"
        print(f"[{status}] Asset verification for pet '{self.pet_id}' ({rel_dir})")
        if self.pet_name is not None:
            print(
                f"  - Name: {self.pet_name} | Frame size: {self.frame_size} "
                f"| Default state: {self.default_state}"
            )
        for state in self.states:
            crisp_flags: list[str] = []
            if state.binary_alpha_only:
                crisp_flags.append("binary-alpha")
            if state.transparent_border:
                crisp_flags.append("clean-border")
            crisp_text = ", ".join(crisp_flags) if crisp_flags else "standard-rgba"
            print(
                f"  - State '{state.state_name}': {state.frame_count} PNGs | "
                f"fps={state.fps}, loop={state.loop}, next_state={state.next_state} "
                f"[{crisp_text}]"
            )
        for warning in self.warnings:
            print(f"  [WARN] {warning}")
        for error in self.errors:
            print(f"  [ERROR] {error}")


def _is_positive_number(value: object) -> bool:
    """Return True if value is a positive int or float (excluding booleans)."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float)) and value > 0


def _validate_manifest_schema(
    manifest_data: object,
    report: VerificationReport,
) -> tuple[tuple[int, int] | None, dict[str, dict[str, object]]]:
    """Validate top-level and per-state fields of `manifest.json`."""
    if not isinstance(manifest_data, dict):
        report.errors.append("manifest.json root must be a JSON object.")
        return None, {}

    for key in MANIFEST_REQUIRED_TOP_LEVEL_KEYS:
        if key not in manifest_data:
            report.errors.append(f"manifest.json missing required field: '{key}'.")

    # Validate name
    name_val = manifest_data.get("name")
    if isinstance(name_val, str) and name_val.strip():
        report.pet_name = name_val
    else:
        report.errors.append("manifest.json 'name' must be a non-empty string.")

    # Validate frame_size
    parsed_size: tuple[int, int] | None = None
    size_val = manifest_data.get("frame_size")
    if (
        isinstance(size_val, list)
        and len(size_val) == 2
        and all(isinstance(dim, int) and not isinstance(dim, bool) and dim > 0 for dim in size_val)
    ):
        parsed_size = (size_val[0], size_val[1])
        report.frame_size = parsed_size
    else:
        report.errors.append(
            "manifest.json 'frame_size' must be a 2-element list of positive integers, e.g. [32, 32]."
        )

    # Validate states dict
    states_val = manifest_data.get("states")
    valid_states: dict[str, dict[str, object]] = {}
    if not isinstance(states_val, dict) or not states_val:
        report.errors.append("manifest.json 'states' must be a non-empty JSON object.")
        return parsed_size, valid_states

    for required_state in REQUIRED_STATES:
        if required_state not in states_val:
            report.errors.append(
                f"manifest.json 'states' missing required protocol state: '{required_state}'."
            )

    # Validate default_state
    default_state_val = manifest_data.get("default_state")
    if isinstance(default_state_val, str) and default_state_val in states_val:
        report.default_state = default_state_val
    else:
        report.errors.append(
            "manifest.json 'default_state' must reference a state declared in 'states'."
        )

    # Validate each state's configuration
    for state_name, state_cfg in states_val.items():
        if not isinstance(state_name, str) or not state_name.strip():
            report.errors.append(f"Invalid state name key in 'states': {state_name!r}.")
            continue
        if not isinstance(state_cfg, dict):
            report.errors.append(f"State '{state_name}' config must be a JSON object.")
            continue

        for req_key in MANIFEST_REQUIRED_STATE_KEYS:
            if req_key not in state_cfg:
                report.errors.append(
                    f"State '{state_name}' missing required field: '{req_key}'."
                )

        fps = state_cfg.get("fps")
        if not _is_positive_number(fps):
            report.errors.append(
                f"State '{state_name}' field 'fps' must be a positive number, got {fps!r}."
            )

        loop = state_cfg.get("loop")
        if not isinstance(loop, bool):
            report.errors.append(
                f"State '{state_name}' field 'loop' must be a boolean, got {loop!r}."
            )

        next_state = state_cfg.get("next_state")
        if loop is False:
            if not isinstance(next_state, str) or next_state not in states_val:
                report.errors.append(
                    f"Non-looping state '{state_name}' must set 'next_state' to a valid "
                    f"declared state, got {next_state!r}."
                )
        elif loop is True:
            if next_state is not None and (
                not isinstance(next_state, str) or next_state not in states_val
            ):
                report.errors.append(
                    f"Looping state '{state_name}' field 'next_state' must be null or a valid "
                    f"declared state, got {next_state!r}."
                )

        valid_states[state_name] = state_cfg

    return parsed_size, valid_states


def _check_frame_image(
    frame_path: Path,
    expected_size: tuple[int, int] | None,
    strict_pixel_art: bool,
    report: VerificationReport,
) -> tuple[bool, bool]:
    """Validate one PNG frame and return `(binary_alpha_only, transparent_border)`."""
    binary_alpha_only = True
    transparent_border = True

    try:
        with Image.open(frame_path) as raw_img:
            raw_img.load()
            mode = raw_img.mode
            size = raw_img.size
            if mode != REQUIRED_IMAGE_MODE:
                report.errors.append(
                    f"{frame_path.name}: expected mode '{REQUIRED_IMAGE_MODE}', got '{mode}'."
                )
                return False, False

            if expected_size is not None and size != expected_size:
                report.errors.append(
                    f"{frame_path.name}: expected size {expected_size}, got {size}."
                )

            alpha_channel = raw_img.getchannel("A")
            alpha_values = list(alpha_channel.getdata())
            min_alpha = min(alpha_values)
            max_alpha = max(alpha_values)

            if min_alpha != 0:
                report.errors.append(
                    f"{frame_path.name}: background lacks transparent pixels (min alpha={min_alpha})."
                )
            if max_alpha == 0:
                report.errors.append(
                    f"{frame_path.name}: image is completely blank (all pixels alpha=0)."
                )

            unique_alphas = set(alpha_values)
            if not unique_alphas.issubset({0, 255}):
                binary_alpha_only = False
                msg = (
                    f"{frame_path.name}: contains semi-transparent alpha values "
                    f"{sorted(unique_alphas - {0, 255})[:5]} (possible anti-aliasing)."
                )
                if strict_pixel_art:
                    report.errors.append(msg)
                else:
                    report.warnings.append(msg)

            width, height = size
            border_alphas = set()
            for x in range(width):
                border_alphas.add(alpha_values[x])  # top row
                border_alphas.add(alpha_values[(height - 1) * width + x])  # bottom row
            for y in range(height):
                border_alphas.add(alpha_values[y * width])  # left col
                border_alphas.add(alpha_values[y * width + (width - 1)])  # right col

            if border_alphas != {0}:
                transparent_border = False
                msg = f"{frame_path.name}: opaque pixel touches outer 1px canvas edge."
                if strict_pixel_art:
                    report.errors.append(msg)
                else:
                    report.warnings.append(msg)

    except (OSError, UnidentifiedImageError) as exc:
        report.errors.append(f"{frame_path.name}: failed to open PNG ({exc}).")
        return False, False

    return binary_alpha_only, transparent_border


def verify_pet_assets(
    pet_id: str = DEFAULT_PET_ID,
    strict_pixel_art: bool = True,
) -> VerificationReport:
    """Verify manifest integrity, state directories, and PNG sprite frames for `pet_id`."""
    pet_dir = get_pet_dir(pet_id)
    manifest_path = get_manifest_path(pet_id)
    report = VerificationReport(
        pet_id=pet_id,
        pet_dir=pet_dir,
        manifest_path=manifest_path,
    )

    if not pet_dir.is_dir():
        report.errors.append(f"Pet directory does not exist: {pet_dir}")
        return report

    if not manifest_path.is_file():
        report.errors.append(f"Missing manifest file: {manifest_path}")
        return report

    try:
        manifest_text = manifest_path.read_text(encoding="utf-8-sig")
        manifest_data = json.loads(manifest_text)
    except (OSError, json.JSONDecodeError) as exc:
        report.errors.append(f"Invalid manifest.json: {exc}")
        return report

    expected_size, states = _validate_manifest_schema(manifest_data, report)

    for state_name, state_cfg in states.items():
        state_dir = pet_dir / state_name
        summary = StateCheckSummary(
            state_name=state_name,
            fps=state_cfg.get("fps", 0),  # type: ignore[arg-type]
            loop=bool(state_cfg.get("loop", False)),
            next_state=state_cfg.get("next_state"),  # type: ignore[arg-type]
        )

        if not state_dir.is_dir():
            report.errors.append(
                f"Declared state directory does not exist: {state_dir}"
            )
            report.states.append(summary)
            continue

        png_files = sorted(
            entry for entry in state_dir.iterdir()
            if entry.is_file() and entry.suffix.lower() == ".png"
        )
        summary.frame_count = len(png_files)

        if len(png_files) < MIN_FRAMES_PER_STATE:
            report.errors.append(
                f"State '{state_name}': expected at least {MIN_FRAMES_PER_STATE} PNGs, "
                f"found {len(png_files)}."
            )

        # Verify strict sequential protocol naming (`frame_00.png`, `frame_01.png`, ...)
        expected_names = [format_frame_filename(i) for i in range(len(png_files))]
        actual_names = [p.name for p in png_files]
        for entry in png_files:
            if parse_frame_index(entry.name) is None:
                report.errors.append(
                    f"State '{state_name}': filename '{entry.name}' does not match "
                    f"protocol pattern 'frame_XX.png'."
                )
        if actual_names != expected_names:
            report.errors.append(
                f"State '{state_name}': frame filenames must be contiguous from frame_00.png "
                f"(expected {expected_names}, found {actual_names})."
            )

        for frame_path in png_files:
            bin_alpha, clean_border = _check_frame_image(
                frame_path=frame_path,
                expected_size=expected_size,
                strict_pixel_art=strict_pixel_art,
                report=report,
            )
            if not bin_alpha:
                summary.binary_alpha_only = False
            if not clean_border:
                summary.transparent_border = False

        report.states.append(summary)

    return report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for asset verification."""
    parser = argparse.ArgumentParser(
        description="Verify pixel pet manifest.json and PNG sprite frame integrity."
    )
    parser.add_argument(
        "--pet-id",
        default=DEFAULT_PET_ID,
        help=f"Target pet directory name under assets/pets/ (default: {DEFAULT_PET_ID}).",
    )
    parser.add_argument(
        "--allow-soft-alpha",
        action="store_true",
        help="Downgrade semi-transparent pixels and edge contact from errors to warnings.",
    )
    args = parser.parse_args(argv)

    report = verify_pet_assets(
        pet_id=args.pet_id,
        strict_pixel_art=not args.allow_soft_alpha,
    )
    report.print_summary(_PROJECT_ROOT)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
