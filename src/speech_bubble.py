"""Crisp pixel-art floating speech bubble widget and external dialogue loader.

Renders a retro chamfered pixel-border speech bubble anchored to the upper-right
of the desktop pet character without altering `PetWindow`'s dimensions or sprite
rendering pipeline. Supports external `dialogues.json` loading with graceful
fallback to a compact `...` pixel placeholder bubble when no lines are configured.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Final

from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget

from src.asset_protocol import get_app_dir, get_bundle_dir

DEFAULT_DIALOGUES_FILENAME: Final[str] = "dialogues.json"
PLACEHOLDER_DIALOGUE_TEXT: Final[str] = "..."
PLACEHOLDER_ANIM_INTERVAL_MS: Final[int] = 320
TYPEWRITER_CHAR_INTERVAL_MS: Final[int] = 70
MIN_TYPEWRITER_HOLD_MS: Final[int] = 1400

# Harmonized palette matching the pet sprite's crisp dark outline & cool-white tone
_BUBBLE_BORDER_COLOR: Final[QColor] = QColor(27, 28, 38, 255)
_BUBBLE_FILL_COLOR: Final[QColor] = QColor(255, 253, 248, 255)
_BUBBLE_SHADE_COLOR: Final[QColor] = QColor(220, 228, 238, 255)
_BUBBLE_TEXT_COLOR: Final[QColor] = QColor(36, 40, 56, 255)
_BUBBLE_DOT_COLOR: Final[QColor] = QColor(78, 88, 104, 255)


class DialogueStore:
    """Fault-tolerant loader for external `dialogues.json` idle speech lines."""

    def __init__(self, dialogues_path: Path | None = None) -> None:
        self._explicit_path: Path | None = (
            Path(dialogues_path) if dialogues_path is not None else None
        )

    @property
    def dialogues_path(self) -> Path:
        """Return the active resolved path to `dialogues.json` (external-first)."""
        if self._explicit_path is not None:
            return self._explicit_path
        external = get_app_dir() / DEFAULT_DIALOGUES_FILENAME
        if external.is_file():
            return external
        bundled = get_bundle_dir() / DEFAULT_DIALOGUES_FILENAME
        if bundled.is_file():
            return bundled
        return external

    @staticmethod
    def _extract_lines(parsed: object) -> tuple[str, ...]:
        """Extract non-empty trimmed strings from either `list[str]` or `{"idle": [...]}`."""
        raw_list: object = None
        if isinstance(parsed, list):
            raw_list = parsed
        elif isinstance(parsed, dict):
            raw_list = parsed.get("idle")

        if not isinstance(raw_list, list):
            return ()

        lines: list[str] = []
        for item in raw_list:
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned:
                    lines.append(cleaned)
        return tuple(lines)

    def load_idle_lines(self) -> tuple[str, ...]:
        """Load configured idle dialogue lines, returning `()` on missing or invalid file."""
        path = self.dialogues_path
        if not path.is_file():
            return ()
        try:
            content = path.read_text(encoding="utf-8-sig")
            parsed = json.loads(content)
        except (OSError, json.JSONDecodeError):
            return ()
        return self._extract_lines(parsed)


class SpeechBubbleWindow(QWidget):
    """Frameless, click-through pixel speech bubble floating at the pet's upper-right."""

    def __init__(
        self,
        *,
        scale: int = 3,
        always_on_top: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._scale: int = max(1, int(scale))
        self._always_on_top: bool = bool(always_on_top)
        self._text: str = ""
        self._is_placeholder: bool = True
        self._anim_step: int = 0
        self._revealed_chars: int = 0
        self._anim_timer: QTimer = QTimer(self)
        self._anim_timer.setSingleShot(False)
        self._anim_timer.timeout.connect(self._on_anim_tick)
        self._pixel_unit: int = self._compute_pixel_unit(self._scale)
        self._body_width: int = 0
        self._body_height: int = 0
        self._tail_height: int = 0
        self._tail_x: int = 0

        self._configure_window_attributes()
        self.set_message(PLACEHOLDER_DIALOGUE_TEXT, is_placeholder=True)

    @staticmethod
    def _compute_pixel_unit(scale: int) -> int:
        """Compute crisp integer pixel-art block size matching the pet scale."""
        return max(2, min(int(scale), 4))

    def _configure_window_attributes(self) -> None:
        """Apply frameless, translucent, click-through, non-activating overlay flags."""
        if sys.platform == "darwin":
            flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window
        else:
            flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
        flags |= (
            Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
        )
        if self._always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

    @property
    def current_text(self) -> str:
        """Return the text currently configured on the speech bubble."""
        return self._text

    @property
    def is_placeholder(self) -> bool:
        """Return True when displaying the empty-dialogue placeholder bubble."""
        return self._is_placeholder

    @property
    def always_on_top(self) -> bool:
        """Return whether stays-on-top is currently enabled on the bubble."""
        return self._always_on_top

    @property
    def scale(self) -> int:
        """Return the current scale factor synchronized from `PetWindow`."""
        return self._scale

    @property
    def visible_text(self) -> str:
        """Return the currently revealed text slice during dialogue animation."""
        if self._is_placeholder:
            return "." * min(3, max(1, (self._anim_step % 4) or 3))
        return self._text[: self._revealed_chars]

    @property
    def is_animating(self) -> bool:
        """Return True while the dot-wave or typewriter reveal animation is active."""
        return self._anim_timer.isActive()

    def recommended_display_duration_ms(self, base_duration_ms: int) -> int:
        """Compute total dwell needed for the dialogue animation + reading hold."""
        if self._is_placeholder:
            return max(1, int(base_duration_ms))
        reveal_ms = len(self._text) * TYPEWRITER_CHAR_INTERVAL_MS
        return max(int(base_duration_ms), reveal_ms + MIN_TYPEWRITER_HOLD_MS)

    def start_dialogue_animation(self) -> None:
        """Start pixel dot animation (placeholder) or typewriter reveal (real text)."""
        self._anim_timer.stop()
        self._anim_step = 0
        if self._is_placeholder:
            self._revealed_chars = 0
            self._anim_timer.start(PLACEHOLDER_ANIM_INTERVAL_MS)
        else:
            self._revealed_chars = 1 if self._text else 0
            if len(self._text) > 1:
                self._anim_timer.start(TYPEWRITER_CHAR_INTERVAL_MS)
        self.update()

    def stop_dialogue_animation(self) -> None:
        """Stop any running bubble animation timer."""
        self._anim_timer.stop()

    def _on_anim_tick(self) -> None:
        """Advance dot wave or typewriter character reveal by one frame."""
        if not self.isVisible():
            self._anim_timer.stop()
            return
        if self._is_placeholder:
            self._anim_step = (self._anim_step + 1) % 6
            self.update()
        else:
            if self._revealed_chars < len(self._text):
                self._revealed_chars += 1
                self.update()
            if self._revealed_chars >= len(self._text):
                self._anim_timer.stop()

    def _build_font(self) -> QFont:
        """Create a crisp readable CJK-friendly font scaled with the pet."""
        font_family = "PingFang SC" if sys.platform == "darwin" else "Microsoft YaHei UI"
        font = QFont(font_family)
        font.setPointSize(max(9, min(14, 6 + self._scale * 2)))
        return font

    def _round_up_to_unit(self, value: int) -> int:
        """Round `value` upward to an exact multiple of `_pixel_unit`."""
        u = self._pixel_unit
        return ((max(u, value) + u - 1) // u) * u

    def _recalculate_layout(self) -> None:
        """Compute pixel-grid-aligned bubble body and stepped tail dimensions."""
        u = self._pixel_unit
        self._tail_height = 3 * u

        if self._is_placeholder or not self._text:
            self._body_width = 16 * u
            self._body_height = 9 * u
        else:
            font = self._build_font()
            metrics = QFontMetrics(font)
            max_text_w = max(132, min(216, 108 + self._scale * 26))
            text_bounds = metrics.boundingRect(
                QRect(0, 0, max_text_w, 400),
                int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
                self._text,
            )
            pad_x = 4 * u
            pad_y = 3 * u
            raw_w = max(16 * u, text_bounds.width() + pad_x * 2)
            raw_h = max(9 * u, text_bounds.height() + pad_y * 2)
            self._body_width = self._round_up_to_unit(raw_w)
            self._body_height = self._round_up_to_unit(raw_h)

        # Position stepped tail consistently near the bottom-left so longer lines expand rightward
        self._tail_x = min(4 * u, max(2 * u, self._body_width - 5 * u))
        self._tail_x = (self._tail_x // u) * u
        self.setFixedSize(self._body_width, self._body_height + self._tail_height)

    def set_scale(self, scale: int) -> None:
        """Synchronize pixel-block sizing and font scale with `PetWindow`."""
        normalized = max(1, int(scale))
        if normalized == self._scale:
            return
        self._scale = normalized
        self._pixel_unit = self._compute_pixel_unit(normalized)
        self._recalculate_layout()
        self.update()

    def set_always_on_top(self, enabled: bool) -> None:
        """Synchronize `WindowStaysOnTopHint` with `PetWindow`, preserving visibility."""
        flag = bool(enabled)
        if flag == self._always_on_top:
            return
        was_visible = self.isVisible()
        self._always_on_top = flag
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, flag)
        if was_visible:
            self.show()
            if flag:
                self.raise_()

    def set_message(self, text: str | None, *, is_placeholder: bool | None = None) -> None:
        """Update displayed bubble content and recompute pixel-aligned bounds."""
        cleaned = (text or "").strip()
        if is_placeholder is None:
            placeholder = not cleaned or cleaned == PLACEHOLDER_DIALOGUE_TEXT
        else:
            placeholder = bool(is_placeholder)

        self._is_placeholder = placeholder
        self._text = PLACEHOLDER_DIALOGUE_TEXT if placeholder else cleaned
        self._anim_step = 0
        self._revealed_chars = len(self._text)
        self._recalculate_layout()
        self.update()

    def tail_tip_local(self) -> QPoint:
        """Return the local pixel coordinate of the bottom-left speech tail tip."""
        u = self._pixel_unit
        return QPoint(max(0, self._tail_x - u), self._body_height + self._tail_height)

    def position_at_anchor(
        self,
        anchor_global: QPoint,
        available_rect: QRect | None = None,
    ) -> QPoint:
        """Move the bubble so its bottom-left tail sits at `anchor_global` (clamped on-screen)."""
        tip = self.tail_tip_local()
        target_x = anchor_global.x() - tip.x()
        target_y = anchor_global.y() - tip.y()

        if available_rect is not None:
            min_x = available_rect.x()
            max_x = max(min_x, available_rect.x() + available_rect.width() - self.width())
            min_y = available_rect.y()
            max_y = max(min_y, available_rect.y() + available_rect.height() - self.height())
            target_x = max(min_x, min(target_x, max_x))
            target_y = max(min_y, min(target_y, max_y))

        final_pos = QPoint(target_x, target_y)
        if final_pos != self.pos():
            self.move(final_pos)
        return final_pos

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        """Render a crisp pixel-art speech bubble with stepped bottom-left tail."""
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)

        # Wipe previous frame cleanly to fully transparent
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        u = self._pixel_unit
        bw = self._body_width
        bh = self._body_height
        tx = self._tail_x

        # 1. Warm off-white interior fill
        painter.fillRect(u, u, bw - 2 * u, bh - 2 * u, _BUBBLE_FILL_COLOR)

        # 2. Subtle pixel inner shade along bottom & right edge
        painter.fillRect(u, bh - 2 * u, bw - 2 * u, u, _BUBBLE_SHADE_COLOR)
        painter.fillRect(bw - 2 * u, u, u, bh - 2 * u, _BUBBLE_SHADE_COLOR)

        # 3. Crisp chamfered pixel border
        painter.fillRect(u, 0, bw - 2 * u, u, _BUBBLE_BORDER_COLOR)            # top
        painter.fillRect(u, bh - u, bw - 2 * u, u, _BUBBLE_BORDER_COLOR)       # bottom
        painter.fillRect(0, u, u, bh - 2 * u, _BUBBLE_BORDER_COLOR)            # left
        painter.fillRect(bw - u, u, u, bh - 2 * u, _BUBBLE_BORDER_COLOR)       # right

        # 4. Crisp 4-connected stepped pixel tail pointing down-left toward the pet's head
        # Open the tail mouth in the bottom border (`tx .. tx + 2u`)
        painter.fillRect(tx, bh - u, 2 * u, u, _BUBBLE_FILL_COLOR)
        painter.fillRect(tx, bh - 2 * u, 2 * u, u, _BUBBLE_FILL_COLOR)
        # Tail row 1 (y = bh): `# W S #`
        painter.fillRect(tx - u, bh, u, u, _BUBBLE_BORDER_COLOR)
        painter.fillRect(tx, bh, u, u, _BUBBLE_FILL_COLOR)
        painter.fillRect(tx + u, bh, u, u, _BUBBLE_SHADE_COLOR)
        painter.fillRect(tx + 2 * u, bh, u, u, _BUBBLE_BORDER_COLOR)
        # Tail row 2 (y = bh + u): `# W #`
        painter.fillRect(tx - u, bh + u, u, u, _BUBBLE_BORDER_COLOR)
        painter.fillRect(tx, bh + u, u, u, _BUBBLE_FILL_COLOR)
        painter.fillRect(tx + u, bh + u, u, u, _BUBBLE_BORDER_COLOR)
        # Tail row 3 tip (y = bh + 2u): `# #`
        painter.fillRect(tx - u, bh + 2 * u, 2 * u, u, _BUBBLE_BORDER_COLOR)

        # 5. Draw either crisp animated pixel-art dots or typewriter-revealed text
        if self._is_placeholder:
            dot_size = u
            dot_gap = 2 * u
            total_dots_w = 3 * dot_size + 2 * dot_gap
            start_x = (bw - total_dots_w) // 2
            base_y = (bh - u - dot_size) // 2
            # Sequence: 1 dot -> 2 dots -> 3 dots -> gentle 1-unit wave across dot 0, 1, 2
            step = self._anim_step % 6
            visible_dots = min(3, step + 1) if step < 3 else 3
            bounce_idx = step - 3 if step >= 3 else -1
            for idx in range(visible_dots):
                dx = start_x + idx * (dot_size + dot_gap)
                dy = base_y - (u if idx == bounce_idx else 0)
                painter.fillRect(dx, dy, dot_size, dot_size, _BUBBLE_DOT_COLOR)
        else:
            painter.setFont(self._build_font())
            painter.setPen(_BUBBLE_TEXT_COLOR)
            text_rect = QRect(3 * u, 2 * u, bw - 6 * u, bh - 4 * u)
            shown_text = self._text[: self._revealed_chars] if self._revealed_chars > 0 else ""
            painter.drawText(
                text_rect,
                int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap),
                shown_text,
            )

        painter.end()

    def hideEvent(self, event) -> None:  # noqa: N802
        """Ensure internal animation timer stops whenever the bubble hides."""
        self._anim_timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        """Stop internal animation timer on close."""
        self._anim_timer.stop()
        super().closeEvent(event)
