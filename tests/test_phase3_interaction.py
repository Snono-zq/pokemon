"""Phase 3 automated unit tests for config persistence, mouse interaction,
auto-sleep, always-on-top visibility, hot-reload resilience, and tray controls.

Uses only the Python standard library (`unittest`, `tempfile`) + PySide6.

Run from `pixel_desktop_pet/`:
    python -B -m unittest tests/test_phase3_interaction.py -v
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from PySide6.QtCore import QEvent, QEventLoop, QPoint, QPointF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QImage, QMouseEvent
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

# Ensure `pixel_desktop_pet/` is importable regardless of working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.animation_engine import AnimationEngine  # noqa: E402
from src.asset_loader import AssetLoader  # noqa: E402
from src.asset_protocol import DEFAULT_PET_ID, get_pet_dir  # noqa: E402
from src.config_store import (  # noqa: E402
    DEFAULT_ALWAYS_ON_TOP,
    DEFAULT_AUTO_SLEEP_SECONDS,
    DEFAULT_SCALE,
    ConfigStore,
    UserConfig,
)
from src.main import build_argument_parser, resolve_effective_config  # noqa: E402
from src.pet_window import PetWindow  # noqa: E402
from src.tray_controller import SUPPORTED_MENU_SCALES, TrayController  # noqa: E402


def _dispatch_left_mouse(
    window: PetWindow,
    event_type: QEvent.Type,
    global_pos: QPoint,
    *,
    buttons: Qt.MouseButton,
) -> None:
    """Synthesize and deliver a Qt6 left-button mouse event to `window`."""
    local_pos = global_pos - window.pos()
    button = (
        Qt.MouseButton.NoButton
        if event_type == QEvent.Type.MouseMove
        else Qt.MouseButton.LeftButton
    )
    event = QMouseEvent(
        event_type,
        QPointF(local_pos),
        QPointF(global_pos),
        button,
        buttons,
        Qt.KeyboardModifier.NoModifier,
    )
    if event_type == QEvent.Type.MouseButtonPress:
        window.mousePressEvent(event)
    elif event_type == QEvent.Type.MouseMove:
        window.mouseMoveEvent(event)
    elif event_type == QEvent.Type.MouseButtonRelease:
        window.mouseReleaseEvent(event)


def _wait_ms(duration_ms: int) -> None:
    """Spin a local Qt event loop for `duration_ms` milliseconds."""
    loop = QEventLoop()
    QTimer.singleShot(duration_ms, loop.quit)
    loop.exec()


class Phase3BaseTestCase(unittest.TestCase):
    """Base test case sharing a single `QApplication` instance."""

    app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        if isinstance(existing, QApplication):
            cls.app = existing
        else:
            cls.app = QApplication([sys.argv[0]])


class TestConfigStore(unittest.TestCase):
    """Verify JSON persistence, defensive fallbacks, and CLI override priority."""

    def test_save_and_load_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "user_config.json"
            store = ConfigStore(config_path=cfg_path)

            original = UserConfig(
                pet_id="custom_cat",
                scale=5,
                always_on_top=False,
                position=(250, 180),
                auto_sleep_seconds=0,
            )
            store.save(original)
            self.assertTrue(cfg_path.is_file())

            loaded = store.load()
            self.assertEqual(loaded, original)

    def test_missing_file_returns_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = ConfigStore(config_path=Path(tmp_dir) / "does_not_exist.json")
            cfg = store.load()
            self.assertEqual(cfg.pet_id, DEFAULT_PET_ID)
            self.assertEqual(cfg.scale, DEFAULT_SCALE)
            self.assertEqual(cfg.always_on_top, DEFAULT_ALWAYS_ON_TOP)
            self.assertIsNone(cfg.position)
            self.assertEqual(cfg.auto_sleep_seconds, DEFAULT_AUTO_SLEEP_SECONDS)

    def test_corrupted_json_returns_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "broken.json"
            cfg_path.write_text("{corrupt json!!!", encoding="utf-8")
            cfg = ConfigStore(config_path=cfg_path).load()
            self.assertEqual(cfg, UserConfig())

    def test_invalid_fields_filtered_to_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "partial_bad.json"
            payload = {
                "pet_id": "../escape",
                "scale": 99,
                "always_on_top": "yes",
                "position": [True, 200],
                "auto_sleep_seconds": "invalid",
            }
            cfg_path.write_text(json.dumps(payload), encoding="utf-8")
            cfg = ConfigStore(config_path=cfg_path).load()
            self.assertEqual(cfg, UserConfig())

            # Valid sibling fields are retained even if one field is bad
            mixed = {
                "pet_id": "default",
                "scale": 3,
                "always_on_top": False,
                "position": [120, 340],
                "auto_sleep_seconds": True,  # bool must NOT be accepted as int
            }
            cfg_path.write_text(json.dumps(mixed), encoding="utf-8")
            cfg2 = ConfigStore(config_path=cfg_path).load()
            self.assertEqual(cfg2.scale, 3)
            self.assertFalse(cfg2.always_on_top)
            self.assertEqual(cfg2.position, (120, 340))
            self.assertEqual(cfg2.auto_sleep_seconds, DEFAULT_AUTO_SLEEP_SECONDS)

    def test_cli_override_precedence_over_config(self) -> None:
        parser = build_argument_parser()
        stored = UserConfig(
            pet_id="stored_pet",
            scale=3,
            always_on_top=False,
            position=(100, 120),
            auto_sleep_seconds=45,
        )

        # No CLI args -> stored config wins
        args_empty = parser.parse_args([])
        eff_empty = resolve_effective_config(stored, args_empty)
        self.assertEqual(eff_empty, stored)

        # Explicit CLI args -> CLI overrides stored config
        args_override = parser.parse_args(
            ["--pet-id", "default", "--scale", "5", "--auto-sleep-seconds", "0"]
        )
        eff_override = resolve_effective_config(stored, args_override)
        self.assertEqual(eff_override.pet_id, "default")
        self.assertEqual(eff_override.scale, 5)
        self.assertEqual(eff_override.auto_sleep_seconds, 0)
        self.assertFalse(eff_override.always_on_top)
        self.assertEqual(eff_override.position, (100, 120))


class TestPetWindowInteractions(Phase3BaseTestCase):
    """Verify tap vs drag distinction, screen clamping, auto-sleep, and visibility."""

    def setUp(self) -> None:
        self.pack = AssetLoader.load(DEFAULT_PET_ID)
        self.engine = AnimationEngine(self.pack)
        self.window = PetWindow(self.engine, scale=4, auto_sleep_seconds=60)

    def tearDown(self) -> None:
        self.engine.stop()
        self.window.close()

    def test_left_tap_triggers_interact_without_moving(self) -> None:
        start_pos = self.window.pos()
        pos_signals: list[tuple[int, int]] = []
        self.window.position_changed.connect(lambda x, y: pos_signals.append((x, y)))

        press_pt = start_pos + QPoint(40, 40)
        # Small jitter (< 5px threshold) still counts as a tap
        jitter_pt = press_pt + QPoint(2, 2)

        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonPress, press_pt, buttons=Qt.MouseButton.LeftButton
        )
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseMove, jitter_pt, buttons=Qt.MouseButton.LeftButton
        )
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonRelease, jitter_pt, buttons=Qt.MouseButton.NoButton
        )

        self.assertEqual(self.engine.current_state, "interact")
        self.assertEqual(self.window.pos(), start_pos)
        self.assertEqual(pos_signals, [])

    def test_left_drag_moves_window_without_triggering_interact_and_wakes_sleep(self) -> None:
        screen = QGuiApplication.primaryScreen()
        self.assertIsNotNone(screen)
        avail = screen.availableGeometry()
        anchor = QPoint(avail.x() + 120, avail.y() + 120)
        self.window.move(anchor)

        # Put pet to sleep first; starting drag must wake it to idle (NOT interact)
        self.engine.set_state("sleep")
        self.assertEqual(self.engine.current_state, "sleep")

        pos_signals: list[tuple[int, int]] = []
        self.window.position_changed.connect(lambda x, y: pos_signals.append((x, y)))

        press_pt = anchor + QPoint(20, 20)
        drag_pt = press_pt + QPoint(60, 40)

        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonPress, press_pt, buttons=Qt.MouseButton.LeftButton
        )
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseMove, drag_pt, buttons=Qt.MouseButton.LeftButton
        )
        self.assertTrue(self.window.is_dragging)
        self.assertEqual(self.engine.current_state, "idle")

        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonRelease, drag_pt, buttons=Qt.MouseButton.NoButton
        )

        self.assertFalse(self.window.is_dragging)
        self.assertEqual(self.engine.current_state, "idle")
        self.assertEqual(self.window.pos(), anchor + QPoint(60, 40))
        self.assertEqual(pos_signals, [(anchor.x() + 60, anchor.y() + 40)])

    def test_drag_clamps_within_available_screen_bounds(self) -> None:
        screen = QGuiApplication.primaryScreen()
        self.assertIsNotNone(screen)
        avail = screen.availableGeometry()
        start = QPoint(avail.x() + 100, avail.y() + 100)
        self.window.move(start)

        press_pt = start + QPoint(10, 10)
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonPress, press_pt, buttons=Qt.MouseButton.LeftButton
        )
        # Attempt dragging far off bottom-right
        far_out = QPoint(avail.x() + avail.width() + 5000, avail.y() + avail.height() + 5000)
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseMove, far_out, buttons=Qt.MouseButton.LeftButton
        )
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonRelease, far_out, buttons=Qt.MouseButton.NoButton
        )

        self.assertLessEqual(self.window.x() + self.window.width(), avail.x() + avail.width())
        self.assertLessEqual(self.window.y() + self.window.height(), avail.y() + avail.height())
        self.assertGreaterEqual(self.window.x(), avail.x())
        self.assertGreaterEqual(self.window.y(), avail.y())

        # Attempt dragging far off top-left
        press_pt2 = self.window.pos() + QPoint(10, 10)
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonPress, press_pt2, buttons=Qt.MouseButton.LeftButton
        )
        far_neg = QPoint(avail.x() - 5000, avail.y() - 5000)
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseMove, far_neg, buttons=Qt.MouseButton.LeftButton
        )
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonRelease, far_neg, buttons=Qt.MouseButton.NoButton
        )

        self.assertGreaterEqual(self.window.x(), avail.x())
        self.assertGreaterEqual(self.window.y(), avail.y())

    def test_restore_position_recovers_from_offline_monitor(self) -> None:
        default_pos = self.window.get_default_position()

        # Coordinates far outside any online screen must fall back to default position
        restored_far = self.window.restore_position((99999, 99999))
        self.assertFalse(restored_far)
        self.assertEqual(self.window.pos(), default_pos)

        restored_neg = self.window.restore_position((-99999, -99999))
        self.assertFalse(restored_neg)
        self.assertEqual(self.window.pos(), default_pos)

        # Valid coordinate on primary screen restores accurately
        avail = QGuiApplication.primaryScreen().availableGeometry()
        valid_xy = (avail.x() + 150, avail.y() + 160)
        restored_ok = self.window.restore_position(valid_xy)
        self.assertTrue(restored_ok)
        self.assertEqual((self.window.x(), self.window.y()), valid_xy)

    def test_auto_sleep_timeout_and_tap_wakeup(self) -> None:
        self.window.set_auto_sleep_ms(120)
        self.assertEqual(self.engine.current_state, "idle")

        # Wait for idle timeout to trigger sleep
        _wait_ms(260)
        self.assertEqual(self.engine.current_state, "sleep")

        # Tapping while asleep wakes pet into `interact`
        press_pt = self.window.pos() + QPoint(32, 32)
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonPress, press_pt, buttons=Qt.MouseButton.LeftButton
        )
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonRelease, press_pt, buttons=Qt.MouseButton.NoButton
        )
        self.assertEqual(self.engine.current_state, "interact")

        # Disabling auto-sleep (<= 0) prevents sleeping while idle
        self.window.set_auto_sleep_seconds(0)
        self.engine.set_state("idle")
        _wait_ms(200)
        self.assertEqual(self.engine.current_state, "idle")

    def test_always_on_top_toggle_preserves_visibility(self) -> None:
        self.window.show()
        QApplication.processEvents()
        self.assertTrue(self.window.isVisible())

        self.window.set_always_on_top(False)
        QApplication.processEvents()
        self.assertTrue(self.window.isVisible())
        self.assertFalse(self.window.always_on_top)
        self.assertFalse(bool(self.window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint))

        self.window.set_always_on_top(True)
        QApplication.processEvents()
        self.assertTrue(self.window.isVisible())
        self.assertTrue(self.window.always_on_top)
        self.assertTrue(bool(self.window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint))


class TestTrayControllerAndHotReload(Phase3BaseTestCase):
    """Verify tray icon, synchronized menus, persistence, and resilient hot-reload."""

    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp_dir.name)
        self.cfg_path = self.tmp_path / "user_config.json"
        self.config_store = ConfigStore(config_path=self.cfg_path)
        self.config = self.config_store.load()

        self.pet_dir = self.tmp_path / "pet_copy"
        shutil.copytree(get_pet_dir(DEFAULT_PET_ID), self.pet_dir)

        self.pack = AssetLoader.load_from_dir(self.pet_dir, pet_id=DEFAULT_PET_ID)
        self.engine = AnimationEngine(self.pack)
        self.window = PetWindow(
            self.engine,
            scale=self.config.scale,
            always_on_top=self.config.always_on_top,
            auto_sleep_seconds=0,
        )
        self.controller = TrayController(
            engine=self.engine,
            window=self.window,
            config_store=self.config_store,
            config=self.config,
            pet_dir_override=self.pet_dir,
            show_notifications=False,
        )

    def tearDown(self) -> None:
        self.controller.cleanup()
        self.window.close()
        self._tmp_dir.cleanup()

    def test_tray_icon_menus_and_visibility_toggle(self) -> None:
        self.assertFalse(self.controller.tray_icon.icon().isNull())
        self.assertIn(self.pack.name, self.controller.tray_icon.toolTip())

        # Verify both tray & window menus contain all declared states & scales
        expected_states = set(self.pack.states.keys())
        for actions_map in (self.controller.tray_state_actions, self.controller.window_state_actions):
            self.assertEqual(set(actions_map.keys()), expected_states)
            self.assertTrue(actions_map["idle"].isChecked())
        for scale_map in (self.controller.tray_scale_actions, self.controller.window_scale_actions):
            self.assertEqual(tuple(scale_map.keys()), SUPPORTED_MENU_SCALES)
            self.assertTrue(scale_map[self.config.scale].isChecked())

        # Show -> Hide -> Show via visibility controls and tray activation
        self.controller.show_pet()
        QApplication.processEvents()
        self.assertTrue(self.window.isVisible())
        self.assertEqual(self.controller.toggle_visibility_action.text(), "隐藏挂件")

        self.controller._on_tray_activated(QSystemTrayIcon.ActivationReason.Trigger)
        QApplication.processEvents()
        self.assertFalse(self.window.isVisible())
        self.assertEqual(self.controller.toggle_visibility_action.text(), "显示挂件")

        self.controller._on_tray_activated(QSystemTrayIcon.ActivationReason.DoubleClick)
        QApplication.processEvents()
        self.assertTrue(self.window.isVisible())
        self.assertEqual(self.controller.toggle_visibility_action.text(), "隐藏挂件")

        # Cleanup hides tray safely and is idempotent
        self.controller.cleanup()
        self.controller.cleanup()
        self.assertFalse(self.controller.tray_icon.isVisible())

    def test_scale_and_always_on_top_menu_sync_and_persistence(self) -> None:
        self.controller.show_pet()
        QApplication.processEvents()

        base_w, base_h = self.pack.frame_size
        for factor in SUPPORTED_MENU_SCALES:
            self.controller.window_scale_actions[factor].trigger()
            self.assertEqual(self.window.scale, factor)
            self.assertEqual(self.window.size(), QSize(base_w * factor, base_h * factor))
            self.assertTrue(self.controller.tray_scale_actions[factor].isChecked())
            self.assertTrue(self.controller.window_scale_actions[factor].isChecked())
            self.assertEqual(self.config_store.load().scale, factor)

        # Toggle always-on-top via tray menu action (True -> False)
        self.controller.tray_always_on_top_action.trigger()
        QApplication.processEvents()
        self.assertFalse(self.window.always_on_top)
        self.assertTrue(self.window.isVisible())
        self.assertFalse(self.controller.window_always_on_top_action.isChecked())
        self.assertFalse(self.config_store.load().always_on_top)

        # Reset position saves `position = None` and returns to default corner
        avail = QGuiApplication.primaryScreen().availableGeometry()
        self.window.move(avail.x() + 80, avail.y() + 80)
        self.window.position_changed.emit(self.window.x(), self.window.y())
        self.assertEqual(self.config_store.load().position, (avail.x() + 80, avail.y() + 80))

        self.controller.reset_position()
        self.assertEqual(self.window.pos(), self.window.get_default_position())
        self.assertIsNone(self.config_store.load().position)

    def test_hot_reload_success_and_error_fallback(self) -> None:
        self.engine.start()

        # 1. Modify idle/frame_00.png & manifest name in isolated temp pet directory
        base_w, base_h = self.pack.frame_size
        custom_img = QImage(base_w, base_h, QImage.Format.Format_RGBA8888)
        custom_img.fill(Qt.GlobalColor.transparent)
        marker_color = QColor(0, 255, 255, 255)
        custom_img.setPixelColor(16, 16, marker_color)
        self.assertTrue(custom_img.save(str(self.pet_dir / "idle" / "frame_00.png"), "PNG"))

        manifest_path = self.pet_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["name"] = "Mochi Reloaded"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        reloaded_names: list[str] = []
        self.controller.assets_reloaded.connect(reloaded_names.append)

        ok, msg = self.controller.reload_assets()
        self.assertTrue(ok, msg=msg)
        self.assertEqual(self.engine.pet_pack.name, "Mochi Reloaded")
        self.assertEqual(reloaded_names, ["Mochi Reloaded"])
        self.assertIn("Mochi Reloaded", self.controller.tray_icon.toolTip())

        # Verify updated pixel actually appears in the active frame
        active_img = self.engine.current_pixmap.toImage().convertToFormat(
            QImage.Format.Format_RGBA8888
        )
        self.assertEqual(active_img.pixelColor(16, 16), marker_color)

        # 2. Break manifest.json -> reload must fail gracefully without crashing or losing old pack
        failed_msgs: list[str] = []
        self.controller.assets_reload_failed.connect(failed_msgs.append)
        manifest_path.write_text("{broken json", encoding="utf-8")

        ok_fail, err_msg = self.controller.reload_assets()
        self.assertFalse(ok_fail)
        self.assertIn("Malformed JSON", err_msg)
        self.assertEqual(len(failed_msgs), 1)
        self.assertEqual(self.engine.pet_pack.name, "Mochi Reloaded")
        self.assertTrue(self.engine.is_running)

        # Old asset pack still advances frames cleanly
        self.engine._on_timeout()
        self.assertEqual(self.engine.current_frame_index, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
