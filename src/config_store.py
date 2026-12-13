"""Persistent user preference storage for Pixel Desktop Pet.

Reads and writes `user_config.json` using the Python standard library with
defensive validation and atomic file replacement so missing, corrupted, or
out-of-range configuration never crashes the application.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from src.asset_protocol import DEFAULT_PET_ID, get_app_dir

DEFAULT_CONFIG_FILENAME: Final[str] = "user_config.json"
DEFAULT_SCALE: Final[int] = 3
MIN_SCALE: Final[int] = 1
MAX_SCALE: Final[int] = 8
DEFAULT_ALWAYS_ON_TOP: Final[bool] = True
DEFAULT_AUTO_SLEEP_SECONDS: Final[int] = 300
DEFAULT_RANDOM_ACTIONS_ENABLED: Final[bool] = True
DEFAULT_IDLE_INTERVAL_SECONDS: Final[int] = 5
MAX_IDLE_INTERVAL_SECONDS: Final[int] = 3600
VALID_SPEECH_FREQUENCIES: Final[tuple[str, ...]] = ("high", "medium", "low", "off")
DEFAULT_SPEECH_FREQUENCY: Final[str] = "medium"


def _is_valid_int(value: object) -> bool:
    """Return True if `value` is an `int` and not a `bool`."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_pet_id(value: object) -> bool:
    """Return True if `value` is a safe single-segment pet directory identifier."""
    if not isinstance(value, str) or not value.strip():
        return False
    if "/" in value or "\\" in value or value in {".", ".."}:
        return False
    return True


@dataclass
class UserConfig:
    """Validated user preference settings for the desktop pet."""

    pet_id: str = DEFAULT_PET_ID
    scale: int = DEFAULT_SCALE
    always_on_top: bool = DEFAULT_ALWAYS_ON_TOP
    position: tuple[int, int] | None = None
    auto_sleep_seconds: int = DEFAULT_AUTO_SLEEP_SECONDS
    random_actions_enabled: bool = DEFAULT_RANDOM_ACTIONS_ENABLED
    idle_interval_seconds: int = DEFAULT_IDLE_INTERVAL_SECONDS
    speech_frequency: str = DEFAULT_SPEECH_FREQUENCY

    def to_dict(self) -> dict[str, Any]:
        """Serialize preferences to a JSON-compatible dictionary."""
        return {
            "pet_id": self.pet_id,
            "scale": self.scale,
            "always_on_top": self.always_on_top,
            "position": [self.position[0], self.position[1]] if self.position is not None else None,
            "auto_sleep_seconds": self.auto_sleep_seconds,
            "random_actions_enabled": self.random_actions_enabled,
            "idle_interval_seconds": self.idle_interval_seconds,
            "speech_frequency": self.speech_frequency,
        }

    @classmethod
    def from_dict(cls, raw: object) -> UserConfig:
        """Construct a `UserConfig`, falling back to defaults for any invalid field."""
        if not isinstance(raw, dict):
            return cls()

        raw_pet_id = raw.get("pet_id")
        pet_id = raw_pet_id if _is_valid_pet_id(raw_pet_id) else DEFAULT_PET_ID

        raw_scale = raw.get("scale")
        if _is_valid_int(raw_scale) and MIN_SCALE <= raw_scale <= MAX_SCALE:
            scale = int(raw_scale)
        else:
            scale = DEFAULT_SCALE

        raw_top = raw.get("always_on_top")
        always_on_top = raw_top if isinstance(raw_top, bool) else DEFAULT_ALWAYS_ON_TOP

        raw_pos = raw.get("position")
        position: tuple[int, int] | None = None
        if (
            isinstance(raw_pos, (list, tuple))
            and len(raw_pos) == 2
            and _is_valid_int(raw_pos[0])
            and _is_valid_int(raw_pos[1])
        ):
            position = (int(raw_pos[0]), int(raw_pos[1]))

        raw_sleep = raw.get("auto_sleep_seconds")
        if _is_valid_int(raw_sleep):
            auto_sleep_seconds = int(raw_sleep)
        else:
            auto_sleep_seconds = DEFAULT_AUTO_SLEEP_SECONDS

        raw_random = raw.get("random_actions_enabled")
        random_actions_enabled = (
            raw_random if isinstance(raw_random, bool) else DEFAULT_RANDOM_ACTIONS_ENABLED
        )

        raw_idle_interval = raw.get("idle_interval_seconds")
        if _is_valid_int(raw_idle_interval) and 0 <= raw_idle_interval <= MAX_IDLE_INTERVAL_SECONDS:
            idle_interval_seconds = int(raw_idle_interval)
        else:
            idle_interval_seconds = DEFAULT_IDLE_INTERVAL_SECONDS

        # Keep `idle_interval_seconds` and `random_actions_enabled` consistent
        if idle_interval_seconds == 0:
            random_actions_enabled = False

        raw_speech_freq = raw.get("speech_frequency")
        if isinstance(raw_speech_freq, str) and raw_speech_freq in VALID_SPEECH_FREQUENCIES:
            speech_frequency = raw_speech_freq
        else:
            speech_frequency = DEFAULT_SPEECH_FREQUENCY

        return cls(
            pet_id=pet_id,
            scale=scale,
            always_on_top=always_on_top,
            position=position,
            auto_sleep_seconds=auto_sleep_seconds,
            random_actions_enabled=random_actions_enabled,
            idle_interval_seconds=idle_interval_seconds,
            speech_frequency=speech_frequency,
        )


class ConfigStore:
    """Fault-tolerant JSON reader/writer for `user_config.json`."""

    def __init__(self, config_path: Path | None = None) -> None:
        if config_path is None:
            self._config_path = get_app_dir() / DEFAULT_CONFIG_FILENAME
        else:
            self._config_path = Path(config_path)

    @property
    def config_path(self) -> Path:
        """Return the resolved path of the JSON configuration file."""
        return self._config_path

    def load(self) -> UserConfig:
        """Load `UserConfig` from disk, returning safe defaults on any error."""
        if not self._config_path.is_file():
            return UserConfig()

        try:
            content = self._config_path.read_text(encoding="utf-8-sig")
            parsed = json.loads(content)
        except (OSError, json.JSONDecodeError):
            return UserConfig()

        return UserConfig.from_dict(parsed)

    def save(self, config: UserConfig) -> None:
        """Atomically persist `UserConfig` to disk as formatted UTF-8 JSON."""
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        sanitized = UserConfig.from_dict(config.to_dict())
        serialized = json.dumps(sanitized.to_dict(), indent=2, ensure_ascii=False) + "\n"

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._config_path.parent,
                prefix=".user_config_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(serialized)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            os.replace(tmp_path, self._config_path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
