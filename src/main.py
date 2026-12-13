"""Application entry point for Pixel Desktop Pet (Phase 3).

Launch from inside `pixel_desktop_pet/`:
    python -m src.main
    python -m src.main --pet-id default --scale 4 --state interact --auto-close-ms 1500
    python -m src.main --config-path /tmp/pet_test.json --auto-sleep-seconds 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from src.animation_engine import AnimationEngine
from src.asset_loader import AssetLoadError
from src.config_store import (
    DEFAULT_AUTO_SLEEP_SECONDS,
    DEFAULT_IDLE_INTERVAL_SECONDS,
    DEFAULT_SCALE,
    DEFAULT_SPEECH_FREQUENCY,
    MAX_IDLE_INTERVAL_SECONDS,
    MAX_SCALE,
    MIN_SCALE,
    VALID_SPEECH_FREQUENCIES,
    ConfigStore,
    UserConfig,
)
from src.pet_registry import PetRegistry
from src.pet_window import PetWindow
from src.speech_bubble import DialogueStore
from src.tray_controller import TrayController


def _parse_positive_int(raw_value: str) -> int:
    """Argparse type validator enforcing a positive integer (`>= 1`)."""
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected a positive integer, got {raw_value!r}."
        ) from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got {value}.")
    return value


def _parse_scale(raw_value: str) -> int:
    """Argparse type validator enforcing a valid integer scale (`1..8`)."""
    value = _parse_positive_int(raw_value)
    if value < MIN_SCALE or value > MAX_SCALE:
        raise argparse.ArgumentTypeError(
            f"Scale must be between {MIN_SCALE} and {MAX_SCALE}, got {value}."
        )
    return value


def _parse_idle_interval(raw_value: str) -> int:
    """Argparse type validator enforcing idle interval seconds (`0..3600`, `0` = always idle)."""
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected a non-negative integer, got {raw_value!r}."
        ) from exc
    if value < 0 or value > MAX_IDLE_INTERVAL_SECONDS:
        raise argparse.ArgumentTypeError(
            f"Idle interval must be between 0 and {MAX_IDLE_INTERVAL_SECONDS}, got {value}."
        )
    return value


def build_argument_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for launching the desktop pet."""
    parser = argparse.ArgumentParser(
        prog="python -m src.main",
        description="Launch the Pixel Desktop Pet transparent overlay widget.",
    )
    parser.add_argument(
        "--pet-id",
        default=None,
        help="Pet asset pack directory name under assets/pets/ (overrides config).",
    )
    parser.add_argument(
        "--scale",
        type=_parse_scale,
        default=None,
        help=(
            f"Integer pixel scale factor ({MIN_SCALE}..{MAX_SCALE}; "
            f"overrides config, default {DEFAULT_SCALE})."
        ),
    )
    parser.add_argument(
        "--state",
        default=None,
        help="Optional initial animation state override (e.g. idle, interact, sleep).",
    )
    parser.add_argument(
        "--auto-close-ms",
        type=_parse_positive_int,
        default=None,
        help="Optional timeout in milliseconds to cleanly close the app (for smoke tests).",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=None,
        help="Optional custom path to user_config.json (for isolated testing).",
    )
    parser.add_argument(
        "--auto-sleep-seconds",
        type=int,
        default=None,
        help=(
            f"Idle timeout in seconds before auto-sleep (<= 0 disables; "
            f"overrides config, default {DEFAULT_AUTO_SLEEP_SECONDS})."
        ),
    )
    parser.add_argument(
        "--no-random-actions",
        action="store_true",
        help="Disable autonomous random extended actions (overrides config).",
    )
    parser.add_argument(
        "--idle-interval-seconds",
        type=_parse_idle_interval,
        default=None,
        help=(
            f"Idle wait duration in seconds before Easter eggs (0 = always idle; "
            f"overrides config, default {DEFAULT_IDLE_INTERVAL_SECONDS})."
        ),
    )
    parser.add_argument(
        "--speech-frequency",
        choices=VALID_SPEECH_FREQUENCIES,
        default=None,
        help=(
            f"Idle speech bubble popup frequency ({'/'.join(VALID_SPEECH_FREQUENCIES)}; "
            f"overrides config, default {DEFAULT_SPEECH_FREQUENCY})."
        ),
    )
    parser.add_argument(
        "--dialogues-path",
        type=Path,
        default=None,
        help="Optional custom path to dialogues.json for idle speech bubble lines.",
    )
    return parser


def resolve_effective_config(
    stored_config: UserConfig,
    args: argparse.Namespace,
) -> UserConfig:
    """Apply CLI explicit overrides over persisted `user_config.json` values."""
    cli_idle = getattr(args, "idle_interval_seconds", None)
    cli_no_random = bool(getattr(args, "no_random_actions", False))
    if cli_no_random:
        idle_interval_seconds = 0
        random_actions_enabled = False
    elif cli_idle is not None:
        idle_interval_seconds = int(cli_idle)
        random_actions_enabled = idle_interval_seconds > 0
    else:
        idle_interval_seconds = stored_config.idle_interval_seconds
        random_actions_enabled = stored_config.random_actions_enabled and (
            idle_interval_seconds > 0
        )

    cli_speech_freq = getattr(args, "speech_frequency", None)
    return UserConfig(
        pet_id=args.pet_id if args.pet_id is not None else stored_config.pet_id,
        scale=args.scale if args.scale is not None else stored_config.scale,
        always_on_top=stored_config.always_on_top,
        position=stored_config.position,
        auto_sleep_seconds=(
            args.auto_sleep_seconds
            if args.auto_sleep_seconds is not None
            else stored_config.auto_sleep_seconds
        ),
        random_actions_enabled=random_actions_enabled,
        idle_interval_seconds=idle_interval_seconds,
        speech_frequency=(
            cli_speech_freq if cli_speech_freq is not None else stored_config.speech_frequency
        ),
    )


def configure_high_dpi_policy() -> None:
    """Apply integer-friendly DPI rounding before `QApplication` initialization.

    `RoundPreferFloor` maps fractional Windows display scaling (125% / 150%) to
    exact integer physical pixel blocks, preventing uneven pixel columns or blur.
    """
    if QApplication.instance() is None:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.RoundPreferFloor
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Initialize Qt, load config & assets, wire tray controller, and launch widget."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    configure_high_dpi_policy()

    app = QApplication.instance()
    if app is None:
        app = QApplication([sys.argv[0]])

    # Keep the resident system tray process alive when the pet window is hidden.
    app.setQuitOnLastWindowClosed(False)

    config_store = ConfigStore(config_path=args.config_path)
    stored_config = config_store.load()
    effective_config = resolve_effective_config(stored_config, args)

    pet_registry = PetRegistry()

    try:
        pet_pack = pet_registry.load_pet(pet_id=effective_config.pet_id)
    except AssetLoadError as exc:
        print(f"[ERROR] Failed to load pet assets: {exc}", file=sys.stderr)
        return 1

    try:
        engine = AnimationEngine(pet_pack=pet_pack, initial_state=args.state)
    except ValueError as exc:
        print(f"[ERROR] Invalid animation state configuration: {exc}", file=sys.stderr)
        return 1

    dialogue_store = DialogueStore(dialogues_path=args.dialogues_path)

    window = PetWindow(
        engine=engine,
        scale=effective_config.scale,
        always_on_top=effective_config.always_on_top,
        auto_sleep_seconds=effective_config.auto_sleep_seconds,
        random_actions_enabled=effective_config.random_actions_enabled,
        idle_interval_seconds=effective_config.idle_interval_seconds,
        speech_frequency=effective_config.speech_frequency,
        idle_dialogues=dialogue_store.load_idle_lines(),
    )

    if effective_config.position is not None:
        restored = window.restore_position(effective_config.position)
        if not restored:
            effective_config.position = None

    controller = TrayController(
        engine=engine,
        window=window,
        config_store=config_store,
        config=effective_config,
        pet_registry=pet_registry,
        dialogue_store=dialogue_store,
    )
    app.aboutToQuit.connect(controller.cleanup)

    if args.auto_close_ms is not None:
        QTimer.singleShot(args.auto_close_ms, controller.request_quit)

    controller.show_tray()
    window.show()
    engine.start()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
