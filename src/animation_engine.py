"""Decoupled Qt animation state machine engine for Pixel Desktop Pet.

Drives sprite frame playback using `QTimer` according to each state's `fps`,
`loop`, and `next_state` configuration in `PetAssetPack`, emitting Qt signals
without coupling to any specific window or interaction layer.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QPixmap

from src.asset_loader import PetAssetPack, StateAnimation


class AnimationEngine(QObject):
    """QTimer-driven finite animation controller decoupled from UI widgets."""

    frame_changed = Signal(QPixmap)
    state_changed = Signal(str)
    assets_reloaded = Signal()

    def __init__(
        self,
        pet_pack: PetAssetPack,
        initial_state: str | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._pet_pack: PetAssetPack = pet_pack

        resolved_state = initial_state if initial_state is not None else pet_pack.default_state
        if resolved_state not in pet_pack.states:
            raise ValueError(
                f"Initial state {resolved_state!r} does not exist in pet '{pet_pack.pet_id}' "
                f"(available: {sorted(pet_pack.states.keys())})."
            )

        self._current_state: str = resolved_state
        self._current_frame_index: int = 0

        self._timer: QTimer = QTimer(self)
        self._timer.setSingleShot(False)
        self._timer.setInterval(self._active_animation().frame_interval_ms)
        self._timer.timeout.connect(self._on_timeout)

    @property
    def pet_pack(self) -> PetAssetPack:
        """Return the currently loaded `PetAssetPack`."""
        return self._pet_pack

    @property
    def current_state(self) -> str:
        """Return the name of the active animation state."""
        return self._current_state

    @property
    def current_animation(self) -> StateAnimation:
        """Return the active `StateAnimation` metadata and frames."""
        return self._active_animation()

    @property
    def available_states(self) -> tuple[str, ...]:
        """Return all state names declared in the active `PetAssetPack`."""
        return tuple(self._pet_pack.states.keys())

    @property
    def current_frame_index(self) -> int:
        """Return the zero-based index of the currently active frame."""
        return self._current_frame_index

    @property
    def current_pixmap(self) -> QPixmap:
        """Return the unscaled `QPixmap` for the active state and frame index."""
        return self._active_animation().frames[self._current_frame_index]

    @property
    def is_running(self) -> bool:
        """Return True if the internal frame timer is active."""
        return self._timer.isActive()

    @property
    def timer_interval_ms(self) -> int:
        """Return the current `QTimer` interval in milliseconds."""
        return self._timer.interval()

    def _active_animation(self) -> StateAnimation:
        """Return the `StateAnimation` corresponding to `_current_state`."""
        return self._pet_pack.get_state(self._current_state)

    def start(self) -> None:
        """Start frame playback from the current state and immediately emit the current frame."""
        self._timer.setInterval(self._active_animation().frame_interval_ms)
        self.frame_changed.emit(self.current_pixmap)
        self._timer.start()

    def stop(self) -> None:
        """Pause/stop the animation timer."""
        self._timer.stop()

    def set_state(self, state_name: str) -> None:
        """Switch to `state_name`, reset to frame 0, update timer interval, and emit signals."""
        if state_name not in self._pet_pack.states:
            raise ValueError(
                f"Unknown state {state_name!r} for pet '{self._pet_pack.pet_id}' "
                f"(available: {sorted(self._pet_pack.states.keys())})."
            )

        state_changed = state_name != self._current_state
        was_running = self._timer.isActive()

        self._current_state = state_name
        self._current_frame_index = 0

        interval_ms = self._active_animation().frame_interval_ms
        self._timer.setInterval(interval_ms)
        if was_running:
            # Restart timer so frame 0 stays on screen for one full frame interval.
            self._timer.start()

        if state_changed:
            self.state_changed.emit(self._current_state)
        self.frame_changed.emit(self.current_pixmap)

    def reload_assets(self, pet_pack: PetAssetPack) -> None:
        """Hot-swap the underlying `PetAssetPack` and smoothly continue playback."""
        was_running = self._timer.isActive()
        previous_state = self._current_state

        self._pet_pack = pet_pack
        target_state = (
            previous_state
            if previous_state in pet_pack.states
            else pet_pack.default_state
        )

        self._current_state = target_state
        self._current_frame_index = 0
        self._timer.setInterval(self._active_animation().frame_interval_ms)

        self.assets_reloaded.emit()
        if target_state != previous_state:
            self.state_changed.emit(self._current_state)
        self.frame_changed.emit(self.current_pixmap)

        if was_running:
            self._timer.start()

    def _on_timeout(self) -> None:
        """Advance to the next frame or transition on completion of non-looping states."""
        animation = self._active_animation()
        last_index = animation.frame_count - 1

        if self._current_frame_index < last_index:
            self._current_frame_index += 1
            self.frame_changed.emit(self.current_pixmap)
            return

        # Currently on the last frame after holding it for one complete frame period.
        if animation.loop:
            self._current_frame_index = 0
            self.frame_changed.emit(self.current_pixmap)
            return

        fallback_state = (
            animation.next_state
            if animation.next_state is not None
            else self._pet_pack.default_state
        )
        self.set_state(fallback_state)
