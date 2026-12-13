"""Frameless, transparent, always-on-top pixel rendering widget for Windows.

Renders sprite frames emitted by `AnimationEngine` using strictly nearest-neighbor
integer scaling (zero smoothing, zero anti-aliasing, zero background residue),
supports left-button drag vs tap interaction, multi-monitor boundary clamping,
idle auto-sleep, dynamic always-on-top toggling, right-click context menus,
and V2 horizontal motion (`walk_left`, `walk_right`, `patrol`) with crisp
nearest-neighbor horizontal mirroring.
"""

from __future__ import annotations

import random
import sys
from typing import Callable, Sequence

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QContextMenuEvent,
    QGuiApplication,
    QHideEvent,
    QKeyEvent,
    QMouseEvent,
    QMoveEvent,
    QPainter,
    QPaintEvent,
    QPixmap,
    QScreen,
    QShowEvent,
)
from PySide6.QtWidgets import QMenu, QWidget

from src.animation_engine import AnimationEngine
from src.asset_loader import build_pet_icon
from src.speech_bubble import PLACEHOLDER_DIALOGUE_TEXT, SpeechBubbleWindow

DEFAULT_SCALE: int = 3
DEFAULT_SCREEN_MARGIN_PX: int = 40
DEFAULT_DRAG_THRESHOLD_PX: int = 5
DEFAULT_AUTO_SLEEP_SECONDS: int = 300
DEFAULT_IDLE_INTERVAL_SECONDS: int = 5
MOTION_TICK_INTERVAL_MS: int = 33  # ~30 FPS smooth horizontal stepping
DEFAULT_RANDOM_INTERVAL_RANGE_MS: tuple[int, int] = (5000, 5000)
DEFAULT_RANDOM_LOOP_DURATION_RANGE_MS: tuple[int, int] = (8000, 12000)
DEFAULT_AUTO_WAKE_RANGE_MS: tuple[int, int] = (20000, 35000)
DEFAULT_SPEECH_INTERVAL_RANGE_MS: tuple[int, int] = (450, 1100)
DEFAULT_SPEECH_RECHECK_RANGE_MS: tuple[int, int] = (3200, 6000)
DEFAULT_SPEECH_DISPLAY_DURATION_MS: int = 2400
DEFAULT_SPEECH_TRIGGER_PROBABILITY: float = 0.65
DEFAULT_SPEECH_FREQUENCY: str = "medium"
SPEECH_FREQUENCY_PRESETS: dict[str, tuple[float, tuple[int, int], tuple[int, int]]] = {
    "high": (0.95, (350, 850), (1600, 3000)),
    "medium": (DEFAULT_SPEECH_TRIGGER_PROBABILITY, DEFAULT_SPEECH_INTERVAL_RANGE_MS, DEFAULT_SPEECH_RECHECK_RANGE_MS),
    "low": (0.30, (600, 1400), (8000, 14000)),
    "off": (0.0, DEFAULT_SPEECH_INTERVAL_RANGE_MS, DEFAULT_SPEECH_RECHECK_RANGE_MS),
}
_SPEECH_ANIMATION_BUFFER_MS: int = 250
_CORE_STATES_EXCLUDED_FROM_RANDOM: frozenset[str] = frozenset({"idle", "interact", "sleep"})


def _normalize_ms_range(value: tuple[int, int], name: str) -> tuple[int, int]:
    """Validate and normalize a `(min_ms, max_ms)` positive integer millisecond range."""
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in value)
    ):
        raise ValueError(f"{name} must be a 2-tuple of positive integers, got {value!r}.")
    low, high = int(value[0]), int(value[1])
    if low > high:
        raise ValueError(f"{name} minimum ({low}) cannot exceed maximum ({high}).")
    return (low, high)


class PetWindow(QWidget):
    """Borderless, translucent desktop widget displaying crisp integer-scaled pixel art."""

    position_changed = Signal(int, int)
    user_interacted = Signal()
    scale_changed = Signal(int)
    always_on_top_changed = Signal(bool)
    random_actions_changed = Signal(bool)
    idle_interval_changed = Signal(int)
    speech_frequency_changed = Signal(str)
    visibility_changed = Signal(bool)
    close_requested = Signal()

    def __init__(
        self,
        engine: AnimationEngine,
        scale: int = DEFAULT_SCALE,
        screen_margin: int = DEFAULT_SCREEN_MARGIN_PX,
        *,
        always_on_top: bool = True,
        auto_sleep_seconds: int = DEFAULT_AUTO_SLEEP_SECONDS,
        initial_position: tuple[int, int] | None = None,
        drag_threshold_px: int = DEFAULT_DRAG_THRESHOLD_PX,
        context_menu_provider: Callable[[], QMenu] | None = None,
        random_actions_enabled: bool = True,
        idle_interval_seconds: int | None = None,
        random_interval_range_ms: tuple[int, int] | None = None,
        random_loop_duration_range_ms: tuple[int, int] = DEFAULT_RANDOM_LOOP_DURATION_RANGE_MS,
        auto_wake_range_ms: tuple[int, int] = DEFAULT_AUTO_WAKE_RANGE_MS,
        speech_enabled: bool = True,
        speech_frequency: str | None = None,
        idle_dialogues: Sequence[str] | None = None,
        speech_show_placeholder_when_empty: bool = True,
        speech_interval_range_ms: tuple[int, int] | None = None,
        speech_recheck_range_ms: tuple[int, int] | None = None,
        speech_display_duration_ms: int = DEFAULT_SPEECH_DISPLAY_DURATION_MS,
        speech_trigger_probability: float | None = None,
        rng: random.Random | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._validate_scale(scale)

        self._engine: AnimationEngine = engine
        self._scale: int = scale
        self._screen_margin: int = screen_margin
        self._always_on_top: bool = bool(always_on_top)
        self._drag_threshold_px: int = max(1, int(drag_threshold_px))
        self._context_menu_provider: Callable[[], QMenu] | None = context_menu_provider

        # Drag / tap state tracking
        self._left_pressed: bool = False
        self._is_dragging: bool = False
        self._press_global_pos: QPoint = QPoint()
        self._drag_offset: QPoint = QPoint()
        self._suppress_visibility_signal: bool = False

        # Inactivity auto-sleep timer (tracks time since last user operation)
        self._auto_sleep_seconds: int = int(auto_sleep_seconds)
        self._idle_sleep_interval_ms: int = (
            self._auto_sleep_seconds * 1000 if self._auto_sleep_seconds > 0 else 0
        )
        self._pending_auto_sleep: bool = False
        self._idle_sleep_timer: QTimer = QTimer(self)
        self._idle_sleep_timer.setSingleShot(True)
        self._idle_sleep_timer.timeout.connect(self._on_idle_timeout)

        # V2 Phase 3 lightweight random action scheduler & auto-wake state
        self._rng: random.Random = rng if rng is not None else random.Random()
        if idle_interval_seconds is not None:
            if isinstance(idle_interval_seconds, bool) or not isinstance(idle_interval_seconds, int) or idle_interval_seconds < 0:
                raise ValueError(
                    f"idle_interval_seconds must be a non-negative integer, got {idle_interval_seconds!r}."
                )
            resolved_idle_seconds = int(idle_interval_seconds)
            self._random_actions_enabled: bool = bool(random_actions_enabled) and (resolved_idle_seconds > 0)
            self._last_positive_idle_interval_seconds: int = (
                resolved_idle_seconds if resolved_idle_seconds > 0 else DEFAULT_IDLE_INTERVAL_SECONDS
            )
            self._idle_interval_seconds: int = (
                resolved_idle_seconds if self._random_actions_enabled else 0
            )
            effective_random_range = (
                random_interval_range_ms
                if random_interval_range_ms is not None
                else (self._last_positive_idle_interval_seconds * 1000, self._last_positive_idle_interval_seconds * 1000)
            )
        else:
            self._random_actions_enabled = bool(random_actions_enabled)
            effective_random_range = (
                random_interval_range_ms
                if random_interval_range_ms is not None
                else DEFAULT_RANDOM_INTERVAL_RANGE_MS
            )
            normalized_preview = _normalize_ms_range(
                effective_random_range, "random_interval_range_ms"
            )
            inferred_seconds = max(1, round(normalized_preview[0] / 1000.0))
            self._last_positive_idle_interval_seconds = inferred_seconds
            self._idle_interval_seconds = inferred_seconds if self._random_actions_enabled else 0

        self._random_interval_range_ms: tuple[int, int] = _normalize_ms_range(
            effective_random_range, "random_interval_range_ms"
        )
        self._random_loop_duration_range_ms: tuple[int, int] = _normalize_ms_range(
            random_loop_duration_range_ms, "random_loop_duration_range_ms"
        )
        self._auto_wake_range_ms: tuple[int, int] = _normalize_ms_range(
            auto_wake_range_ms, "auto_wake_range_ms"
        )
        self._last_random_action: str | None = None
        self._active_random_loop_state: str | None = None
        self._auto_sleeping: bool = False
        self._triggering_random_state: str | None = None
        self._triggering_auto_sleep: bool = False
        self._pending_random_action: bool = False

        self._random_action_timer: QTimer = QTimer(self)
        self._random_action_timer.setSingleShot(True)
        self._random_action_timer.timeout.connect(self._on_random_action_timeout)

        self._random_loop_stop_timer: QTimer = QTimer(self)
        self._random_loop_stop_timer.setSingleShot(True)
        self._random_loop_stop_timer.timeout.connect(self._on_random_loop_stop_timeout)

        self._auto_wake_timer: QTimer = QTimer(self)
        self._auto_wake_timer.setSingleShot(True)
        self._auto_wake_timer.timeout.connect(self._on_auto_wake_timeout)

        # Upper-right pixel speech bubble & idle random popup timers
        if speech_frequency is not None:
            if speech_frequency not in SPEECH_FREQUENCY_PRESETS:
                raise ValueError(
                    f"speech_frequency must be one of {tuple(SPEECH_FREQUENCY_PRESETS.keys())}, "
                    f"got {speech_frequency!r}."
                )
            resolved_speech_freq = speech_frequency
        else:
            resolved_speech_freq = DEFAULT_SPEECH_FREQUENCY if speech_enabled else "off"

        preset_prob, preset_init_range, preset_recheck_range = SPEECH_FREQUENCY_PRESETS[
            resolved_speech_freq
        ]
        self._speech_frequency: str = resolved_speech_freq
        self._last_active_speech_frequency: str = (
            resolved_speech_freq if resolved_speech_freq != "off" else DEFAULT_SPEECH_FREQUENCY
        )
        self._speech_enabled: bool = bool(speech_enabled) and (resolved_speech_freq != "off")
        self._speech_show_placeholder_when_empty: bool = bool(speech_show_placeholder_when_empty)
        self._idle_dialogues: tuple[str, ...] = tuple(
            line.strip() for line in (idle_dialogues or ()) if isinstance(line, str) and line.strip()
        )
        self._last_spoken_line: str | None = None
        self._speech_interval_range_ms: tuple[int, int] = _normalize_ms_range(
            speech_interval_range_ms if speech_interval_range_ms is not None else preset_init_range,
            "speech_interval_range_ms",
        )
        self._speech_recheck_range_ms: tuple[int, int] = _normalize_ms_range(
            speech_recheck_range_ms if speech_recheck_range_ms is not None else preset_recheck_range,
            "speech_recheck_range_ms",
        )
        if (
            isinstance(speech_display_duration_ms, bool)
            or not isinstance(speech_display_duration_ms, int)
            or speech_display_duration_ms <= 0
        ):
            raise ValueError(
                f"speech_display_duration_ms must be a positive integer, got {speech_display_duration_ms!r}."
            )
        self._speech_display_duration_ms: int = int(speech_display_duration_ms)
        resolved_prob = (
            float(speech_trigger_probability)
            if speech_trigger_probability is not None
            else preset_prob
        )
        self._speech_trigger_probability: float = max(0.0, min(1.0, resolved_prob))
        self._speech_bubble: SpeechBubbleWindow = SpeechBubbleWindow(
            scale=self._scale,
            always_on_top=self._always_on_top,
        )
        self._speech_trigger_timer: QTimer = QTimer(self)
        self._speech_trigger_timer.setSingleShot(True)
        self._speech_trigger_timer.timeout.connect(self._on_speech_trigger_timeout)

        self._speech_hide_timer: QTimer = QTimer(self)
        self._speech_hide_timer.setSingleShot(True)
        self._speech_hide_timer.timeout.connect(self._on_speech_hide_timeout)

        # V2 horizontal motion & mirroring state
        self._motion_direction: int = 1  # +1 right (natural), -1 left (mirrored)
        self._facing_mirrored: bool = False
        self._pos_x_accum: float = 0.0
        self._motion_timer: QTimer = QTimer(self)
        self._motion_timer.setSingleShot(False)
        self._motion_timer.setInterval(MOTION_TICK_INTERVAL_MS)
        self._motion_timer.timeout.connect(self._on_motion_tick)

        # Sprite state
        self._raw_pixmap: QPixmap = engine.current_pixmap
        self._base_size: QSize = self._resolve_base_size(self._raw_pixmap)
        self._sprite_opaque_bbox: QRect = self._compute_default_sprite_bbox()
        self._scaled_pixmap: QPixmap = QPixmap()

        self._configure_window_attributes()
        self.refresh_window_icon()
        self._refresh_scaled_pixmap()
        self._update_fixed_size()

        if initial_position is not None:
            self.restore_position(initial_position)
        else:
            self.move_to_default_position(margin=self._screen_margin)
        self._pos_x_accum = float(self.x())

        self._engine.frame_changed.connect(self._on_frame_changed)
        self._engine.state_changed.connect(self._on_engine_state_changed)
        self._engine.assets_reloaded.connect(self._on_engine_assets_reloaded)
        self.reset_idle_timer()
        self._sync_motion_for_current_state()
        self._sync_random_timers_for_current_state()
        self._sync_speech_timers_for_current_state()

    @staticmethod
    def _validate_scale(scale: int) -> None:
        """Ensure scale factor is a positive integer."""
        if isinstance(scale, bool) or not isinstance(scale, int) or scale < 1:
            raise ValueError(f"Scale must be a positive integer (>= 1), got {scale!r}.")

    def _resolve_base_size(self, pixmap: QPixmap) -> QSize:
        """Resolve unscaled frame dimensions from pixmap or loaded pet metadata."""
        if not pixmap.isNull():
            return pixmap.size()
        width, height = self._engine.pet_pack.frame_size
        return QSize(width, height)

    def _configure_window_attributes(self) -> None:
        """Apply frameless, optional stays-on-top, tool-window, and transparent attributes."""
        if sys.platform == "darwin":
            # On macOS, Qt.Tool creates an NSPanel with hidesOnDeactivate=YES which hides the
            # pet whenever another app receives focus; use Qt.Window + LSUIElement instead.
            flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window
        else:
            flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
        if self._always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    @property
    def scale(self) -> int:
        """Return the current integer pixel scaling factor."""
        return self._scale

    @property
    def always_on_top(self) -> bool:
        """Return whether the window currently has `WindowStaysOnTopHint` enabled."""
        return self._always_on_top

    @property
    def auto_sleep_seconds(self) -> int:
        """Return the configured idle auto-sleep timeout in seconds (`<= 0` means disabled)."""
        return self._auto_sleep_seconds

    @property
    def is_dragging(self) -> bool:
        """Return True while the user is actively dragging the pet widget."""
        return self._is_dragging

    @property
    def is_mirrored(self) -> bool:
        """Return True when the current sprite is horizontally mirrored (facing left)."""
        return self._facing_mirrored

    @property
    def motion_direction(self) -> int:
        """Return current horizontal movement direction (`+1` right, `-1` left)."""
        return self._motion_direction

    @property
    def is_motion_active(self) -> bool:
        """Return True if the horizontal movement timer is currently running."""
        return self._motion_timer.isActive()

    @property
    def random_actions_enabled(self) -> bool:
        """Return whether autonomous random extended actions & auto-wake are enabled."""
        return self._random_actions_enabled

    @property
    def idle_interval_seconds(self) -> int:
        """Return idle wait duration before Easter eggs (`0` means always idle)."""
        return self._idle_interval_seconds if self._random_actions_enabled else 0

    @property
    def last_random_action(self) -> str | None:
        """Return the last action state name triggered by the random scheduler."""
        return self._last_random_action

    @property
    def is_auto_sleeping(self) -> bool:
        """Return True when the current `sleep` state was triggered by idle auto-sleep."""
        return self._auto_sleeping

    @property
    def is_random_loop_active(self) -> bool:
        """Return True when a randomly triggered looping action is currently timed to end."""
        return self._active_random_loop_state is not None

    @property
    def current_scaled_pixmap(self) -> QPixmap:
        """Return the nearest-neighbor scaled `QPixmap` currently prepared for painting."""
        return self._scaled_pixmap

    @property
    def speech_bubble(self) -> SpeechBubbleWindow:
        """Return the companion pixel speech bubble floating at the character's upper-right."""
        return self._speech_bubble

    @property
    def idle_dialogues(self) -> tuple[str, ...]:
        """Return the currently loaded list of idle speech lines."""
        return self._idle_dialogues

    @property
    def speech_enabled(self) -> bool:
        """Return whether random idle speech popups are enabled."""
        return self._speech_enabled

    @property
    def speech_frequency(self) -> str:
        """Return active speech popup frequency preset (`high`, `medium`, `low`, `off`)."""
        return self._speech_frequency if self._speech_enabled else "off"

    def set_speech_frequency(self, frequency: str) -> None:
        """Apply a named idle speech frequency preset (`high`, `medium`, `low`, `off`)."""
        if frequency not in SPEECH_FREQUENCY_PRESETS:
            raise ValueError(
                f"speech_frequency must be one of {tuple(SPEECH_FREQUENCY_PRESETS.keys())}, "
                f"got {frequency!r}."
            )
        prev_freq = self.speech_frequency
        prob, init_range, recheck_range = SPEECH_FREQUENCY_PRESETS[frequency]
        self._speech_frequency = frequency
        self._speech_trigger_probability = prob
        self._speech_interval_range_ms = init_range
        self._speech_recheck_range_ms = recheck_range
        if frequency == "off":
            self._speech_enabled = False
            self._speech_trigger_timer.stop()
            self.hide_speech_bubble()
        else:
            self._last_active_speech_frequency = frequency
            self._speech_enabled = True
            self._sync_speech_timers_for_current_state()
        self.reset_idle_timer()
        if self.speech_frequency != prev_freq:
            self.speech_frequency_changed.emit(self.speech_frequency)

    def set_idle_dialogues(self, lines: Sequence[str]) -> None:
        """Update idle dialogue lines (safe for hot-reloading external `dialogues.json`)."""
        self._idle_dialogues = tuple(
            line.strip() for line in lines if isinstance(line, str) and line.strip()
        )
        if self._last_spoken_line not in self._idle_dialogues:
            self._last_spoken_line = None

    def set_speech_enabled(self, enabled: bool) -> None:
        """Enable or disable idle speech bubble popups."""
        flag = bool(enabled)
        if flag == self._speech_enabled:
            return
        if not flag:
            self.set_speech_frequency("off")
        else:
            self.set_speech_frequency(self._last_active_speech_frequency)

    def _compute_default_sprite_bbox(self) -> QRect:
        """Find the tight opaque pixel bounding box of the default state's first frame."""
        pack = self._engine.pet_pack
        default_anim = pack.states.get(pack.default_state)
        pixmap = default_anim.frames[0] if default_anim and default_anim.frames else self._raw_pixmap
        if pixmap.isNull():
            return QRect(0, 0, self._base_size.width(), self._base_size.height())

        img = pixmap.toImage()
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
            return QRect(0, 0, w, h)
        return QRect(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)

    def get_speech_anchor_global(self) -> QPoint:
        """Compute the global anchor point right beside the character's upper-right head."""
        bbox = self._sprite_opaque_bbox
        # Anchor right beside the upper-right curve of the character's head so the bubble
        # stays close and visually connected even on canvases with generous VFX headroom.
        char_right = bbox.x() + bbox.width()
        char_top = bbox.y()
        anchor_local_x = max(0, (char_right - 3) * self._scale)
        anchor_local_y = max(0, (char_top + 4) * self._scale)
        return self.pos() + QPoint(anchor_local_x, anchor_local_y)

    def _reposition_speech_bubble(self) -> None:
        """Keep the companion speech bubble anchored to the character's upper-right."""
        screen = self._resolve_target_screen(self.pos())
        avail = screen.availableGeometry() if screen is not None else None
        self._speech_bubble.position_at_anchor(self.get_speech_anchor_global(), avail)

    def _pick_idle_dialogue(self) -> tuple[str, bool] | None:
        """Select a dialogue line `(text, is_placeholder)` for idle popup."""
        if self._idle_dialogues:
            if len(self._idle_dialogues) >= 2 and self._last_spoken_line in self._idle_dialogues:
                candidates = [
                    line for line in self._idle_dialogues if line != self._last_spoken_line
                ]
            else:
                candidates = list(self._idle_dialogues)
            chosen = self._rng.choice(candidates)
            self._last_spoken_line = chosen
            return (chosen, False)
        if self._speech_show_placeholder_when_empty:
            return (PLACEHOLDER_DIALOGUE_TEXT, True)
        return None

    def show_speech_bubble(
        self,
        text: str | None = None,
        *,
        duration_ms: int | None = None,
    ) -> bool:
        """Display the upper-right pixel speech bubble and schedule automatic hide."""
        if text is not None:
            cleaned = text.strip()
            if not cleaned:
                if not self._speech_show_placeholder_when_empty:
                    return False
                chosen_text, is_placeholder = PLACEHOLDER_DIALOGUE_TEXT, True
            else:
                chosen_text, is_placeholder = cleaned, (cleaned == PLACEHOLDER_DIALOGUE_TEXT)
        else:
            picked = self._pick_idle_dialogue()
            if picked is None:
                return False
            chosen_text, is_placeholder = picked

        self._speech_bubble.set_scale(self._scale)
        self._speech_bubble.set_always_on_top(self._always_on_top)
        self._speech_bubble.set_message(chosen_text, is_placeholder=is_placeholder)
        self._reposition_speech_bubble()
        self._speech_bubble.show()
        self._speech_bubble.start_dialogue_animation()
        if self._always_on_top:
            self._speech_bubble.raise_()

        hold_ms = (
            self._speech_bubble.recommended_display_duration_ms(
                self._speech_display_duration_ms
            )
            if duration_ms is None
            else max(1, int(duration_ms))
        )
        self._speech_hide_timer.start(hold_ms)
        return True

    def hide_speech_bubble(self) -> None:
        """Immediately hide the companion speech bubble and stop its animation/hide timer."""
        self._speech_hide_timer.stop()
        self._speech_bubble.stop_dialogue_animation()
        if self._speech_bubble.isVisible():
            self._speech_bubble.hide()

    def _schedule_idle_speech(self, *, recheck: bool = False) -> None:
        """Schedule the next random idle speech bubble roll."""
        self._speech_trigger_timer.stop()
        if (
            not self._speech_enabled
            or self._left_pressed
            or self._is_dragging
            or self._engine.current_state != "idle"
            or (not self._idle_dialogues and not self._speech_show_placeholder_when_empty)
        ):
            return
        low, high = self._speech_recheck_range_ms if recheck else self._speech_interval_range_ms
        self._speech_trigger_timer.start(self._rng.randint(low, high))

    def _sync_speech_timers_for_current_state(self) -> None:
        """Keep speech bubbles strictly inside `idle`; hide immediately during any animation."""
        state_name = self._engine.current_state
        if not self._speech_enabled:
            self._speech_trigger_timer.stop()
            self.hide_speech_bubble()
            return

        if state_name == "idle":
            if not self._speech_bubble.isVisible():
                self._schedule_idle_speech(recheck=False)
        else:
            # Never show or keep a dialogue box open during Easter-egg, interact, or sleep animations
            self._speech_trigger_timer.stop()
            self.hide_speech_bubble()

    def _on_speech_trigger_timeout(self) -> None:
        """Randomly pop up the upper-right speech bubble while visible and idle."""
        if (
            not self._speech_enabled
            or not self.isVisible()
            or self._left_pressed
            or self._is_dragging
            or self._engine.current_state != "idle"
            or self._speech_bubble.isVisible()
        ):
            return
        if self._rng.random() > self._speech_trigger_probability:
            self._schedule_idle_speech(recheck=True)
            return

        picked = self._pick_idle_dialogue()
        if picked is None:
            return
        chosen_text, is_placeholder = picked
        self._speech_bubble.set_message(chosen_text, is_placeholder=is_placeholder)
        needed_ms = self._speech_bubble.recommended_display_duration_ms(
            self._speech_display_duration_ms
        )

        # Ensure the full dialogue animation completes cleanly BEFORE the next Easter-egg starts
        if self._random_action_timer.isActive():
            remaining_ms = self._random_action_timer.remainingTime()
            if remaining_ms >= 0 and remaining_ms < needed_ms + _SPEECH_ANIMATION_BUFFER_MS:
                return

        self.show_speech_bubble(chosen_text, duration_ms=needed_ms)

    def _on_speech_hide_timeout(self) -> None:
        """Hide the speech bubble after its dialogue animation completes."""
        self.hide_speech_bubble()
        if self._pending_random_action:
            self._pending_random_action = False
            if (
                self._random_actions_enabled
                and not self._left_pressed
                and not self._is_dragging
                and self._engine.current_state == "idle"
            ):
                self._on_random_action_timeout()
                return
        if self.isVisible() and self._engine.current_state == "idle":
            self._schedule_idle_speech(recheck=True)

    def set_context_menu_provider(self, provider: Callable[[], QMenu] | None) -> None:
        """Attach a callback returning the right-click context `QMenu`."""
        self._context_menu_provider = provider

    def refresh_window_icon(self) -> None:
        """Sync the window icon with the active pet pack's default first frame."""
        self.setWindowIcon(build_pet_icon(self._engine.pet_pack))

    def set_scale(self, scale: int) -> None:
        """Update the integer scaling factor, resize widget bounds, and keep on-screen."""
        self._validate_scale(scale)
        if scale == self._scale:
            return
        self._scale = scale
        self._refresh_scaled_pixmap()
        self._update_fixed_size()
        self._clamp_current_position()
        self._pos_x_accum = float(self.x())
        self._speech_bubble.set_scale(self._scale)
        if self._speech_bubble.isVisible():
            self._reposition_speech_bubble()
        self.reset_idle_timer()
        self.update()
        self.scale_changed.emit(self._scale)

    def set_always_on_top(self, enabled: bool) -> None:
        """Toggle `WindowStaysOnTopHint`, preserving visibility on Windows."""
        flag_enabled = bool(enabled)
        if flag_enabled == self._always_on_top:
            return
        was_visible = self.isVisible()
        self._always_on_top = flag_enabled

        self._suppress_visibility_signal = True
        try:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, flag_enabled)
            if was_visible:
                self.show()
                if flag_enabled:
                    self.raise_()
        finally:
            self._suppress_visibility_signal = False

        self._speech_bubble.set_always_on_top(self._always_on_top)
        self.always_on_top_changed.emit(self._always_on_top)

    def set_auto_sleep_seconds(self, seconds: int) -> None:
        """Update idle auto-sleep timeout in seconds (`<= 0` disables auto-sleep)."""
        if isinstance(seconds, bool) or not isinstance(seconds, int):
            raise ValueError(f"auto_sleep_seconds must be an integer, got {seconds!r}.")
        self._auto_sleep_seconds = seconds
        self._idle_sleep_interval_ms = seconds * 1000 if seconds > 0 else 0
        self.reset_idle_timer()

    def set_auto_sleep_ms(self, interval_ms: int) -> None:
        """Configure idle auto-sleep timeout in milliseconds (useful for automated tests)."""
        if isinstance(interval_ms, bool) or not isinstance(interval_ms, int):
            raise ValueError(f"interval_ms must be an integer, got {interval_ms!r}.")
        self._idle_sleep_interval_ms = max(0, interval_ms)
        self._auto_sleep_seconds = (
            max(1, round(interval_ms / 1000.0)) if interval_ms > 0 else 0
        )
        self.reset_idle_timer()

    def reset_idle_timer(self) -> None:
        """Restart the no-user-activity auto-sleep countdown (paused while already sleeping)."""
        self._pending_auto_sleep = False
        if self._idle_sleep_interval_ms <= 0:
            self._idle_sleep_timer.stop()
            return
        if self._engine.current_state == "sleep":
            self._idle_sleep_timer.stop()
        else:
            self._idle_sleep_timer.start(self._idle_sleep_interval_ms)

    def set_idle_interval_seconds(self, seconds: int) -> None:
        """Set idle wait duration before Easter eggs (`0` = always idle, no Easter eggs)."""
        if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds < 0:
            raise ValueError(
                f"idle_interval_seconds must be a non-negative integer, got {seconds!r}."
            )
        new_seconds = int(seconds)
        prev_seconds = self.idle_interval_seconds
        prev_enabled = self._random_actions_enabled

        if new_seconds == 0:
            self._idle_interval_seconds = 0
            self._random_actions_enabled = False
            self._cancel_random_timers(clear_context=True)
        else:
            self._idle_interval_seconds = new_seconds
            self._last_positive_idle_interval_seconds = new_seconds
            self._random_interval_range_ms = (new_seconds * 1000, new_seconds * 1000)
            self._random_actions_enabled = True
            self._pending_random_action = False
            self._sync_random_timers_for_current_state()

        self.reset_idle_timer()
        if self._random_actions_enabled != prev_enabled:
            self.random_actions_changed.emit(self._random_actions_enabled)
        if self.idle_interval_seconds != prev_seconds:
            self.idle_interval_changed.emit(self.idle_interval_seconds)

    def set_random_actions_enabled(self, enabled: bool) -> None:
        """Enable or disable autonomous random extended actions and auto-wake."""
        flag = bool(enabled)
        if flag == self._random_actions_enabled:
            return
        prev_seconds = self.idle_interval_seconds
        self._random_actions_enabled = flag
        if not flag:
            self._idle_interval_seconds = 0
            self._cancel_random_timers(clear_context=True)
        else:
            self._idle_interval_seconds = self._last_positive_idle_interval_seconds
            self._sync_random_timers_for_current_state()
        self.reset_idle_timer()
        self.random_actions_changed.emit(self._random_actions_enabled)
        if self.idle_interval_seconds != prev_seconds:
            self.idle_interval_changed.emit(self.idle_interval_seconds)

    def get_random_action_pool(self) -> list[str]:
        """Return extended state names eligible for random triggering."""
        return [
            state_name
            for state_name in self._engine.pet_pack.states.keys()
            if state_name not in _CORE_STATES_EXCLUDED_FROM_RANDOM
        ]

    def _pick_next_random_action(self) -> str | None:
        """Select a random extended action, avoiding immediate consecutive repeats."""
        pool = self.get_random_action_pool()
        if not pool:
            return None
        if len(pool) >= 2 and self._last_random_action in pool:
            candidates = [name for name in pool if name != self._last_random_action]
        else:
            candidates = pool
        return self._rng.choice(candidates)

    def _cancel_random_timers(self, *, clear_context: bool = False) -> None:
        """Stop all random-action and auto-wake timers."""
        self._random_action_timer.stop()
        self._random_loop_stop_timer.stop()
        self._auto_wake_timer.stop()
        self._pending_random_action = False
        if clear_context:
            self._active_random_loop_state = None
            self._auto_sleeping = False

    def _schedule_random_action(self) -> None:
        """Schedule the next random extended action when enabled and in `idle`."""
        self._random_action_timer.stop()
        if (
            not self._random_actions_enabled
            or self._left_pressed
            or self._is_dragging
            or self._engine.current_state != "idle"
            or not self.get_random_action_pool()
        ):
            return
        low, high = self._random_interval_range_ms
        delay_ms = self._rng.randint(low, high)
        self._random_action_timer.start(delay_ms)

    def _schedule_random_loop_stop(self, state_name: str) -> None:
        """Schedule an automatic return to `idle` for a randomly triggered looping action."""
        self._random_loop_stop_timer.stop()
        self._active_random_loop_state = state_name
        if not self._random_actions_enabled or self._left_pressed or self._is_dragging:
            return
        low, high = self._random_loop_duration_range_ms
        duration_ms = self._rng.randint(low, high)
        self._random_loop_stop_timer.start(duration_ms)

    def _schedule_auto_wake(self) -> None:
        """Schedule automatic wakeup from idle-triggered sleep when random actions are on."""
        self._auto_wake_timer.stop()
        if (
            not self._random_actions_enabled
            or not self._auto_sleeping
            or self._left_pressed
            or self._is_dragging
            or self._engine.current_state != "sleep"
        ):
            return
        low, high = self._auto_wake_range_ms
        delay_ms = self._rng.randint(low, high)
        self._auto_wake_timer.start(delay_ms)

    def _sync_random_timers_for_current_state(self) -> None:
        """Reconcile random action, loop stop, and auto-wake timers with current state."""
        state_name = self._engine.current_state
        if not self._random_actions_enabled:
            self._cancel_random_timers(clear_context=True)
            return

        if state_name == "idle":
            self._random_loop_stop_timer.stop()
            self._auto_wake_timer.stop()
            self._active_random_loop_state = None
            self._auto_sleeping = False
            self._schedule_random_action()
        elif state_name == "sleep":
            self._random_action_timer.stop()
            self._random_loop_stop_timer.stop()
            self._active_random_loop_state = None
            if self._auto_sleeping:
                self._schedule_auto_wake()
            else:
                self._auto_wake_timer.stop()
        else:
            self._random_action_timer.stop()
            self._auto_wake_timer.stop()
            self._auto_sleeping = False
            if self._active_random_loop_state == state_name:
                if not self._random_loop_stop_timer.isActive():
                    self._schedule_random_loop_stop(state_name)
            else:
                self._random_loop_stop_timer.stop()
                self._active_random_loop_state = None

    def apply_manual_state(self, state_name: str) -> None:
        """Switch to `state_name` due to explicit user menu action (never auto-cut/auto-wake)."""
        self._cancel_random_timers(clear_context=True)
        if state_name in self._engine.pet_pack.states:
            self._engine.set_state(state_name)
            self.reset_idle_timer()
            self._sync_random_timers_for_current_state()

    def _on_random_action_timeout(self) -> None:
        """Trigger a random extended action while idle and untouched by the user."""
        if (
            not self._random_actions_enabled
            or self._left_pressed
            or self._is_dragging
            or self._engine.current_state != "idle"
        ):
            return
        if self._speech_bubble.isVisible():
            # Let the in-progress idle dialogue animation finish cleanly before starting an Easter egg
            self._pending_random_action = True
            return
        chosen = self._pick_next_random_action()
        if chosen is None:
            return
        self._last_random_action = chosen
        self._triggering_random_state = chosen
        try:
            self._engine.set_state(chosen)
        finally:
            self._triggering_random_state = None

    def _on_random_loop_stop_timeout(self) -> None:
        """Return to `idle` after a randomly triggered looping action completes its stay."""
        if (
            self._left_pressed
            or self._is_dragging
            or self._active_random_loop_state is None
            or self._engine.current_state != self._active_random_loop_state
        ):
            return
        self._active_random_loop_state = None
        self._engine.set_state(self._engine.pet_pack.default_state)

    def _on_auto_wake_timeout(self) -> None:
        """Autonomously wake up from idle-triggered sleep back to `idle`."""
        if (
            not self._random_actions_enabled
            or not self._auto_sleeping
            or self._left_pressed
            or self._is_dragging
            or self._engine.current_state != "sleep"
        ):
            return
        self._auto_sleeping = False
        self._engine.set_state(self._engine.pet_pack.default_state)
        self.reset_idle_timer()

    def _on_engine_state_changed(self, state_name: str) -> None:
        """Sync inactivity auto-sleep, random scheduler, speech bubble, and motion on state change."""
        if state_name == "sleep":
            self._idle_sleep_timer.stop()
            self._pending_auto_sleep = False
        elif state_name == "idle" and self._pending_auto_sleep:
            self._pending_auto_sleep = False
            if (
                self._idle_sleep_interval_ms > 0
                and not self._left_pressed
                and not self._is_dragging
                and "sleep" in self._engine.pet_pack.states
            ):
                self._triggering_auto_sleep = True
                try:
                    self._engine.set_state("sleep")
                finally:
                    self._triggering_auto_sleep = False
                return
        elif state_name == "idle" and self._idle_sleep_interval_ms > 0 and not self._idle_sleep_timer.isActive():
            self._idle_sleep_timer.start(self._idle_sleep_interval_ms)

        if state_name == "sleep" and self._triggering_auto_sleep:
            self._auto_sleeping = True
        else:
            self._auto_sleeping = False

        if (
            state_name == self._triggering_random_state
            and self._engine.current_animation.loop
        ):
            self._active_random_loop_state = state_name
        else:
            self._active_random_loop_state = None

        self._sync_motion_for_current_state()
        self._sync_random_timers_for_current_state()
        self._sync_speech_timers_for_current_state()

    def _on_engine_assets_reloaded(self) -> None:
        """Refresh icon, motion, and random scheduler when a new asset pack is loaded."""
        self.refresh_window_icon()
        self._sprite_opaque_bbox = self._compute_default_sprite_bbox()
        if self._speech_bubble.isVisible():
            self._reposition_speech_bubble()
        if self._last_random_action not in self._engine.pet_pack.states:
            self._last_random_action = None
        self._cancel_random_timers(clear_context=True)
        self.reset_idle_timer()
        self._sync_motion_for_current_state()
        self._sync_random_timers_for_current_state()
        self._sync_speech_timers_for_current_state()

    def _on_idle_timeout(self) -> None:
        """Transition into auto-sleep after inactivity timeout (5 min default)."""
        if self._is_dragging or self._left_pressed:
            return
        if self._engine.current_state == "sleep":
            return
        if "sleep" not in self._engine.pet_pack.states:
            return
        if self._engine.current_state != "idle":
            # Wait for the current Easter-egg / interact animation to finish cleanly, then sleep
            self._pending_auto_sleep = True
            return
        self._pending_auto_sleep = False
        self._triggering_auto_sleep = True
        try:
            self._engine.set_state("sleep")
        finally:
            self._triggering_auto_sleep = False

    def _set_facing_mirrored(self, mirrored: bool) -> None:
        """Switch horizontal sprite mirroring and repaint if orientation changed."""
        flag = bool(mirrored)
        if flag == self._facing_mirrored:
            return
        self._facing_mirrored = flag
        self._refresh_scaled_pixmap()
        self.update()

    def _sync_motion_for_current_state(self) -> None:
        """Configure motion direction, mirroring, and timer for the active state."""
        anim = self._engine.current_animation
        motion = anim.motion
        speed = anim.move_speed

        if motion == "none" or speed <= 0.0:
            self._motion_timer.stop()
            self._set_facing_mirrored(False)
            return

        if motion == "walk_left":
            self._motion_direction = -1
            self._set_facing_mirrored(True)
        elif motion == "walk_right":
            self._motion_direction = 1
            self._set_facing_mirrored(False)
        elif motion == "patrol":
            self._set_facing_mirrored(self._motion_direction < 0)

        self._pos_x_accum = float(self.x())
        if not self._left_pressed and not self._is_dragging:
            if not self._motion_timer.isActive():
                self._motion_timer.start()

    def _on_motion_tick(self) -> None:
        """Periodic timer callback advancing horizontal movement."""
        self.step_motion()

    def step_motion(self, dt_seconds: float | None = None) -> None:
        """Advance one horizontal movement step for `walk_left`, `walk_right`, or `patrol`."""
        if self._left_pressed or self._is_dragging:
            return

        anim = self._engine.current_animation
        motion = anim.motion
        speed = anim.move_speed
        if motion == "none" or speed <= 0.0:
            self._motion_timer.stop()
            return

        screen = self._resolve_target_screen(self.pos())
        if screen is None:
            return
        available = screen.availableGeometry()
        min_x = available.x()
        max_x = max(min_x, available.x() + available.width() - self.width())

        if abs(self._pos_x_accum - float(self.x())) > 1.5:
            self._pos_x_accum = float(self.x())

        dt = dt_seconds if dt_seconds is not None else (self._motion_timer.interval() / 1000.0)
        next_x = self._pos_x_accum + (self._motion_direction * speed * dt)

        if motion == "patrol":
            if next_x <= min_x:
                next_x = float(min_x)
                self._motion_direction = 1
                self._set_facing_mirrored(False)
            elif next_x >= max_x:
                next_x = float(max_x)
                self._motion_direction = -1
                self._set_facing_mirrored(True)
        elif motion == "walk_left":
            if next_x <= min_x:
                next_x = float(min_x)
        elif motion == "walk_right":
            if next_x >= max_x:
                next_x = float(max_x)

        self._pos_x_accum = next_x
        target_int_x = max(min_x, min(int(round(next_x)), max_x))
        if target_int_x != self.x():
            self.move(target_int_x, self.y())

    def _resolve_target_screen(
        self,
        pos: QPoint,
        reference_global_pos: QPoint | None = None,
    ) -> QScreen | None:
        """Choose the most relevant online screen for clamping `pos`."""
        screen: QScreen | None = None
        if reference_global_pos is not None:
            screen = QGuiApplication.screenAt(reference_global_pos)
        if screen is None:
            center = QPoint(pos.x() + self.width() // 2, pos.y() + self.height() // 2)
            screen = QGuiApplication.screenAt(center)
        if screen is None:
            screen = self.screen()
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        return screen

    def clamp_position_to_screen(
        self,
        pos: QPoint,
        reference_global_pos: QPoint | None = None,
        screen: QScreen | None = None,
    ) -> QPoint:
        """Clamp top-left `pos` so the entire pet widget stays inside `availableGeometry()`."""
        target_screen = (
            screen
            if screen is not None
            else self._resolve_target_screen(pos, reference_global_pos=reference_global_pos)
        )
        if target_screen is None:
            return QPoint(pos)

        available = target_screen.availableGeometry()
        min_x = available.x()
        max_x = max(min_x, available.x() + available.width() - self.width())
        min_y = available.y()
        max_y = max(min_y, available.y() + available.height() - self.height())

        clamped_x = max(min_x, min(pos.x(), max_x))
        clamped_y = max(min_y, min(pos.y(), max_y))
        return QPoint(clamped_x, clamped_y)

    def _clamp_current_position(self) -> None:
        """Ensure the current window coordinates remain fully visible on-screen."""
        current = self.pos()
        clamped = self.clamp_position_to_screen(current)
        if clamped != current:
            self.move(clamped)

    def get_default_position(self, margin: int = DEFAULT_SCREEN_MARGIN_PX) -> QPoint:
        """Compute the default bottom-right anchor on the primary screen work area."""
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return QPoint(0, 0)
        available = screen.availableGeometry()
        target_x = available.x() + available.width() - self.width() - margin
        target_y = available.y() + available.height() - self.height() - margin
        clamped_x = max(available.x(), target_x)
        clamped_y = max(available.y(), target_y)
        return QPoint(clamped_x, clamped_y)

    def move_to_default_position(self, margin: int = DEFAULT_SCREEN_MARGIN_PX) -> None:
        """Place the window near the bottom-right corner of the primary screen work area."""
        self.move(self.get_default_position(margin=margin))
        self._pos_x_accum = float(self.x())

    def restore_position(self, saved_pos: tuple[int, int] | None) -> bool:
        """Restore a saved `(x, y)` coordinate if it intersects an online screen."""
        if saved_pos is None:
            self.move_to_default_position(margin=self._screen_margin)
            return False

        saved_point = QPoint(int(saved_pos[0]), int(saved_pos[1]))
        saved_rect = QRect(saved_point, self.size())

        matched_screen: QScreen | None = None
        for screen in QGuiApplication.screens():
            if screen.availableGeometry().intersects(saved_rect):
                matched_screen = screen
                break

        if matched_screen is None:
            self.move_to_default_position(margin=self._screen_margin)
            return False

        clamped = self.clamp_position_to_screen(saved_point, screen=matched_screen)
        self.move(clamped)
        self._pos_x_accum = float(self.x())
        return True

    def _update_fixed_size(self) -> None:
        """Sync fixed widget dimensions to `(base_width * scale, base_height * scale)`."""
        target_width = self._base_size.width() * self._scale
        target_height = self._base_size.height() * self._scale
        self.setFixedSize(target_width, target_height)

    def _refresh_scaled_pixmap(self) -> None:
        """Rebuild the scaled sprite using exact mirroring and strict nearest-neighbor."""
        if self._raw_pixmap.isNull():
            self._scaled_pixmap = QPixmap()
            return

        source_pixmap = self._raw_pixmap
        if self._facing_mirrored:
            mirrored_image = self._raw_pixmap.toImage().mirrored(True, False)
            source_pixmap = QPixmap.fromImage(mirrored_image)

        target_width = self._base_size.width() * self._scale
        target_height = self._base_size.height() * self._scale
        self._scaled_pixmap = source_pixmap.scaled(
            target_width,
            target_height,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )

    def _on_frame_changed(self, pixmap: QPixmap) -> None:
        """Receive a new unscaled frame from `AnimationEngine` and trigger repaint."""
        self._raw_pixmap = pixmap
        new_base_size = self._resolve_base_size(pixmap)
        if new_base_size != self._base_size:
            self._base_size = new_base_size
            self._update_fixed_size()
            self._clamp_current_position()
            self._pos_x_accum = float(self.x())
        self._refresh_scaled_pixmap()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        """Clear to transparent and draw the nearest-neighbor scaled pixel sprite."""
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        # Explicitly wipe previous frame pixels to transparent to prevent ghosting.
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        if not self._scaled_pixmap.isNull():
            painter.drawPixmap(0, 0, self._scaled_pixmap)
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Record press position to differentiate left-button tap vs drag."""
        if event.button() == Qt.MouseButton.LeftButton:
            global_pos = event.globalPosition().toPoint()
            self._left_pressed = True
            self._is_dragging = False
            self._press_global_pos = global_pos
            self._drag_offset = self.frameGeometry().topLeft() - global_pos
            self._motion_timer.stop()
            self._cancel_random_timers(clear_context=False)
            self._speech_trigger_timer.stop()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Promote press to drag once threshold is met and move within screen bounds."""
        if self._left_pressed and bool(event.buttons() & Qt.MouseButton.LeftButton):
            global_pos = event.globalPosition().toPoint()
            if not self._is_dragging:
                delta = global_pos - self._press_global_pos
                dist_sq = delta.x() * delta.x() + delta.y() * delta.y()
                if dist_sq >= self._drag_threshold_px * self._drag_threshold_px:
                    self._is_dragging = True
                    if self._engine.current_state == "sleep":
                        self._engine.set_state(self._engine.pet_pack.default_state)
                    self.reset_idle_timer()

            if self._is_dragging:
                desired_top_left = global_pos + self._drag_offset
                clamped = self.clamp_position_to_screen(
                    desired_top_left,
                    reference_global_pos=global_pos,
                )
                self.move(clamped)
                self._pos_x_accum = float(self.x())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Complete drag (persist position) or recognize tap (trigger interact)."""
        if event.button() == Qt.MouseButton.LeftButton and self._left_pressed:
            was_dragging = self._is_dragging
            self._left_pressed = False
            self._is_dragging = False
            self._pos_x_accum = float(self.x())

            if was_dragging:
                self._auto_sleeping = False
                self._active_random_loop_state = None
                self.reset_idle_timer()
                self.position_changed.emit(self.x(), self.y())
                self.user_interacted.emit()
            else:
                self._auto_sleeping = False
                self._active_random_loop_state = None
                if "interact" in self._engine.pet_pack.states:
                    self._engine.set_state("interact")
                elif self._engine.current_state == "sleep":
                    self._engine.set_state(self._engine.pet_pack.default_state)
                self.reset_idle_timer()
                self.user_interacted.emit()

            self._sync_motion_for_current_state()
            self._sync_random_timers_for_current_state()
            self._sync_speech_timers_for_current_state()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def moveEvent(self, event: QMoveEvent) -> None:  # noqa: N802
        """Keep the companion speech bubble anchored to the pet's upper-right while moving."""
        super().moveEvent(event)
        if self._speech_bubble.isVisible():
            self._reposition_speech_bubble()

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        """Display the shared Chinese context menu at the cursor position."""
        if self._context_menu_provider is not None:
            menu = self._context_menu_provider()
            menu.exec(event.globalPos())
            event.accept()
            return
        super().contextMenuEvent(event)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        """Notify listeners and resume timers when the pet window becomes visible."""
        super().showEvent(event)
        if not self._suppress_visibility_signal:
            self.visibility_changed.emit(True)
            self._sync_motion_for_current_state()
            self._sync_random_timers_for_current_state()
            self._sync_speech_timers_for_current_state()

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        """Notify listeners and pause timers when the pet window is hidden."""
        super().hideEvent(event)
        if not self._suppress_visibility_signal:
            self._motion_timer.stop()
            self._cancel_random_timers(clear_context=False)
            self._speech_trigger_timer.stop()
            self.hide_speech_bubble()
            self.visibility_changed.emit(False)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Stop internal timers when the window closes."""
        self._motion_timer.stop()
        self._idle_sleep_timer.stop()
        self._cancel_random_timers(clear_context=True)
        self._speech_trigger_timer.stop()
        self.hide_speech_bubble()
        self._speech_bubble.close()
        super().closeEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        """Allow cleanly closing/quitting the desktop pet via Escape."""
        if event.key() == Qt.Key.Key_Escape:
            self.close_requested.emit()
            self.close()
            event.accept()
            return
        super().keyPressEvent(event)
