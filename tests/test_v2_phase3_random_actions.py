"""V2 Phase 3 automated unit tests for the lightweight random action scheduler,
autonomous auto-wake vs manual sleep, random-loop vs manual reading behavior,
config persistence (`scale=3`, `random_actions_enabled`), and smart single-pet
menu simplification.

Uses only the Python standard library (`unittest`, `tempfile`, `random`) + PySide6.

Run from `pixel_desktop_pet/`:
    python -B -m unittest tests/test_v2_phase3_random_actions.py -v
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from PySide6.QtCore import QEvent, QEventLoop, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

# Ensure `pixel_desktop_pet/` is importable regardless of working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.animation_engine import AnimationEngine  # noqa: E402
from src.asset_loader import AssetLoader, PetAssetPack, StateAnimation  # noqa: E402
from src.asset_protocol import DEFAULT_PET_ID, get_pet_dir  # noqa: E402
from src.config_store import (  # noqa: E402
    DEFAULT_AUTO_SLEEP_SECONDS,
    DEFAULT_IDLE_INTERVAL_SECONDS,
    DEFAULT_RANDOM_ACTIONS_ENABLED,
    DEFAULT_SCALE,
    DEFAULT_SPEECH_FREQUENCY,
    VALID_SPEECH_FREQUENCIES,
    ConfigStore,
    UserConfig,
)
from src.main import build_argument_parser, resolve_effective_config  # noqa: E402
from src.pet_registry import PetRegistry  # noqa: E402
from src.pet_window import (  # noqa: E402
    DEFAULT_RANDOM_INTERVAL_RANGE_MS,
    SPEECH_FREQUENCY_PRESETS,
    PetWindow,
)
from src.speech_bubble import DialogueStore, PLACEHOLDER_DIALOGUE_TEXT  # noqa: E402
from src.tray_controller import (  # noqa: E402
    SUPPORTED_IDLE_INTERVALS,
    SUPPORTED_SPEECH_FREQUENCIES,
    TrayController,
)


def _wait_ms(duration_ms: int) -> None:
    """Run a local Qt event loop for `duration_ms` milliseconds."""
    loop = QEventLoop()
    QTimer.singleShot(duration_ms, loop.quit)
    loop.exec()


def _dispatch_left_mouse(
    window: PetWindow,
    event_type: QEvent.Type,
    global_pos: QPoint,
    *,
    buttons: Qt.MouseButton,
) -> None:
    """Synthesize and dispatch a left-button `QMouseEvent` to `window`."""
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


class V2Phase3BaseTestCase(unittest.TestCase):
    """Base test case sharing a single `QApplication` instance."""

    app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        if isinstance(existing, QApplication):
            cls.app = existing
        else:
            cls.app = QApplication([sys.argv[0]])


class TestConfigStoreV2Phase3(unittest.TestCase):
    """Verify updated `DEFAULT_SCALE=3`, `random_actions_enabled`, and CLI override."""

    def test_defaults_and_legacy_config_backward_compatibility(self) -> None:
        self.assertEqual(DEFAULT_SCALE, 3)
        self.assertEqual(DEFAULT_AUTO_SLEEP_SECONDS, 300)
        self.assertEqual(DEFAULT_IDLE_INTERVAL_SECONDS, 5)
        self.assertEqual(DEFAULT_SPEECH_FREQUENCY, "medium")
        self.assertEqual(VALID_SPEECH_FREQUENCIES, ("high", "medium", "low", "off"))
        self.assertTrue(DEFAULT_RANDOM_ACTIONS_ENABLED)

        with tempfile.TemporaryDirectory() as tmp_str:
            cfg_path = Path(tmp_str) / "user_config.json"
            # Legacy V1/V2 config missing `random_actions_enabled`
            legacy_payload = {
                "pet_id": "default",
                "scale": 4,
                "always_on_top": True,
                "position": [100, 200],
                "auto_sleep_seconds": 60,
            }
            cfg_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

            loaded = ConfigStore(config_path=cfg_path).load()
            self.assertEqual(loaded.scale, 4)
            self.assertTrue(loaded.random_actions_enabled)

            # Invalid non-bool value falls back cleanly to True
            bad_payload = dict(legacy_payload, random_actions_enabled="false")
            cfg_path.write_text(json.dumps(bad_payload), encoding="utf-8")
            self.assertTrue(ConfigStore(config_path=cfg_path).load().random_actions_enabled)

            # Explicit False round-trips cleanly
            store = ConfigStore(config_path=cfg_path)
            store.save(UserConfig(scale=3, random_actions_enabled=False))
            reloaded = store.load()
            self.assertEqual(reloaded.scale, 3)
            self.assertFalse(reloaded.random_actions_enabled)

    def test_cli_no_random_actions_override(self) -> None:
        parser = build_argument_parser()
        stored = UserConfig(scale=3, random_actions_enabled=True)

        eff_default = resolve_effective_config(stored, parser.parse_args([]))
        self.assertTrue(eff_default.random_actions_enabled)

        eff_disabled = resolve_effective_config(
            stored, parser.parse_args(["--no-random-actions"])
        )
        self.assertFalse(eff_disabled.random_actions_enabled)
        self.assertEqual(eff_disabled.idle_interval_seconds, 0)

        eff_60 = resolve_effective_config(
            stored, parser.parse_args(["--idle-interval-seconds", "60"])
        )
        self.assertTrue(eff_60.random_actions_enabled)
        self.assertEqual(eff_60.idle_interval_seconds, 60)

        eff_always = resolve_effective_config(
            stored, parser.parse_args(["--idle-interval-seconds", "0"])
        )
        self.assertFalse(eff_always.random_actions_enabled)
        self.assertEqual(eff_always.idle_interval_seconds, 0)

        eff_speech = resolve_effective_config(
            stored, parser.parse_args(["--speech-frequency", "low"])
        )
        self.assertEqual(eff_speech.speech_frequency, "low")


class TestRandomActionScheduler(V2Phase3BaseTestCase):
    """Verify random selection, anti-repeat, loop/non-loop handling, auto-wake, and drag guard."""

    def setUp(self) -> None:
        self.real_pack = AssetLoader.load(DEFAULT_PET_ID)
        # Fast-FPS wrapper over real frames so multi-round real-timer tests run crisply
        fast_states: dict[str, StateAnimation] = {}
        for name, anim in self.real_pack.states.items():
            fast_states[name] = StateAnimation(
                name=anim.name,
                frames=anim.frames[:2],
                fps=50.0,  # 20ms per frame -> 40ms full cycle for 2-frame non-looping action
                loop=anim.loop,
                next_state=anim.next_state,
                label=anim.label,
                description=anim.description,
                motion=anim.motion,
                move_speed=anim.move_speed,
            )
        self.fast_pack = PetAssetPack(
            pet_id=self.real_pack.pet_id,
            name=self.real_pack.name,
            frame_size=self.real_pack.frame_size,
            default_state=self.real_pack.default_state,
            states=fast_states,
            pet_dir=self.real_pack.pet_dir,
            description=self.real_pack.description,
            schema_version=self.real_pack.schema_version,
        )

    def test_random_pool_covers_all_5_actions_without_consecutive_repeats(self) -> None:
        self.assertEqual(DEFAULT_RANDOM_INTERVAL_RANGE_MS, (5000, 5000))
        engine = AnimationEngine(self.real_pack)
        window = PetWindow(
            engine,
            auto_sleep_seconds=0,
            random_actions_enabled=True,
            random_interval_range_ms=(5000, 6000),
            rng=random.Random(12345),
        )
        try:
            expected_pool = {"archery", "sun_umbrella", "bike_fall", "reading", "badminton"}
            self.assertEqual(set(window.get_random_action_pool()), expected_pool)

            triggered: list[str] = []
            for _ in range(30):
                engine.set_state("idle")
                window._on_random_action_timeout()
                chosen = engine.current_state
                self.assertIn(chosen, expected_pool)
                if triggered:
                    self.assertNotEqual(
                        chosen,
                        triggered[-1],
                        msg=f"Consecutive duplicate random action triggered: {chosen}",
                    )
                triggered.append(chosen)

            self.assertEqual(set(triggered), expected_pool)
        finally:
            engine.stop()
            window.close()

    def test_non_looping_random_action_returns_to_idle_and_schedules_next_round(self) -> None:
        # Restrict pool to 2 non-looping actions (`archery`, `badminton`) for deterministic flow
        non_loop_states = {
            k: v
            for k, v in self.fast_pack.states.items()
            if k in {"idle", "interact", "sleep", "archery", "badminton"}
        }
        pack = PetAssetPack(
            pet_id="fast_nonloop",
            name="Fast NonLoop",
            frame_size=(72, 72),
            default_state="idle",
            states=non_loop_states,
            pet_dir=self.real_pack.pet_dir,
        )
        engine = AnimationEngine(pack)
        window = PetWindow(
            engine,
            auto_sleep_seconds=0,
            random_actions_enabled=True,
            random_interval_range_ms=(45, 45),
            rng=random.Random(7),
        )
        history: list[str] = []
        engine.state_changed.connect(history.append)
        try:
            engine.start()
            _wait_ms(320)

            # Should have played at least 2 random actions separated by `idle` without repeating
            played = [s for s in history if s in {"archery", "badminton"}]
            self.assertGreaterEqual(len(played), 2, msg=f"Observed history: {history}")
            self.assertIn("idle", history)
            for idx in range(1, len(played)):
                self.assertNotEqual(played[idx], played[idx - 1])
        finally:
            engine.stop()
            window.close()

    def test_looping_reading_auto_stops_when_random_but_persists_when_manual(self) -> None:
        # Restrict extended pool to only `reading` (loop=True)
        reading_only_states = {
            k: v
            for k, v in self.fast_pack.states.items()
            if k in {"idle", "interact", "sleep", "reading"}
        }
        pack = PetAssetPack(
            pet_id="reading_only",
            name="Reading Only",
            frame_size=(72, 72),
            default_state="idle",
            states=reading_only_states,
            pet_dir=self.real_pack.pet_dir,
        )
        engine = AnimationEngine(pack)
        window = PetWindow(
            engine,
            auto_sleep_seconds=0,
            random_actions_enabled=True,
            random_interval_range_ms=(50, 50),
            random_loop_duration_range_ms=(80, 80),
            rng=random.Random(1),
        )
        transitions: list[str] = []
        engine.state_changed.connect(transitions.append)
        try:
            engine.start()
            # 1. Wait for random trigger -> reading -> auto return to idle
            _wait_ms(220)
            self.assertIn("reading", transitions)
            self.assertIn("idle", transitions)
            first_reading = transitions.index("reading")
            self.assertIn(
                "idle",
                transitions[first_reading + 1 :],
                msg=f"Random `reading` did not auto-return to idle: {transitions}",
            )

            # 2. Manual selection of `reading` MUST stay in `reading` indefinitely!
            window.apply_manual_state("reading")
            self.assertEqual(engine.current_state, "reading")
            self.assertFalse(window.is_random_loop_active)
            _wait_ms(220)
            self.assertEqual(engine.current_state, "reading")
        finally:
            engine.stop()
            window.close()

    def test_auto_sleep_wakes_autonomously_while_manual_sleep_stays_asleep(self) -> None:
        engine = AnimationEngine(self.fast_pack)
        window = PetWindow(
            engine,
            auto_sleep_seconds=0,
            random_actions_enabled=True,
            random_interval_range_ms=(5000, 6000),  # keep idle clean for auto-sleep check
            auto_wake_range_ms=(80, 80),
            rng=random.Random(3),
        )
        transitions: list[str] = []
        engine.state_changed.connect(transitions.append)
        try:
            # 1. Idle timeout triggers auto-sleep -> auto-wakes back to idle
            wake_loop = QEventLoop()

            def _on_transition(state_name: str) -> None:
                if state_name == "idle" and "sleep" in transitions:
                    wake_loop.quit()

            engine.state_changed.connect(_on_transition)
            QTimer.singleShot(1000, wake_loop.quit)  # Safety guard

            window.set_auto_sleep_ms(60)
            _wait_ms(95)
            self.assertEqual(engine.current_state, "sleep")
            self.assertTrue(window.is_auto_sleeping)

            # Wait strictly until autonomous wakeup fires (avoiding re-entering 2nd sleep cycle)
            if engine.current_state == "sleep":
                wake_loop.exec()
            self.assertEqual(engine.current_state, "idle")
            self.assertFalse(window.is_auto_sleeping)
            self.assertEqual(transitions[:2], ["sleep", "idle"])

            # 2. Manual selection of `sleep` MUST NOT auto-wake!
            window.set_auto_sleep_seconds(0)
            window.apply_manual_state("sleep")
            self.assertEqual(engine.current_state, "sleep")
            self.assertFalse(window.is_auto_sleeping)
            _wait_ms(200)
            self.assertEqual(engine.current_state, "sleep")
        finally:
            engine.stop()
            window.close()

    def test_dragging_blocks_random_actions_and_toggle_disables_with_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_root = Path(tmp_str)
            cfg_store = ConfigStore(config_path=tmp_root / "user_config.json")
            cfg = cfg_store.load()
            self.assertTrue(cfg.random_actions_enabled)

            engine = AnimationEngine(self.fast_pack)
            window = PetWindow(
                engine,
                scale=cfg.scale,
                auto_sleep_seconds=0,
                random_actions_enabled=cfg.random_actions_enabled,
                random_interval_range_ms=(50, 50),
                rng=random.Random(9),
            )
            controller = TrayController(
                engine=engine,
                window=window,
                config_store=cfg_store,
                config=cfg,
                show_notifications=False,
            )
            try:
                # 1. Start drag before timer fires -> no random action may trigger while dragging
                press_pt = window.pos() + QPoint(24, 24)
                drag_pt = press_pt + QPoint(30, 15)
                _dispatch_left_mouse(
                    window, QEvent.Type.MouseButtonPress, press_pt, buttons=Qt.MouseButton.LeftButton
                )
                _dispatch_left_mouse(
                    window, QEvent.Type.MouseMove, drag_pt, buttons=Qt.MouseButton.LeftButton
                )
                self.assertTrue(window.is_dragging)
                _wait_ms(140)
                self.assertEqual(engine.current_state, "idle")

                _dispatch_left_mouse(
                    window, QEvent.Type.MouseButtonRelease, drag_pt, buttons=Qt.MouseButton.NoButton
                )

                # 2. Toggle off `随机动作` via menu -> syncs both menus, persists False, stops triggers
                self.assertTrue(controller.tray_random_actions_action.isChecked())
                self.assertTrue(controller.window_random_actions_action.isChecked())

                controller.window_random_actions_action.trigger()
                self.assertFalse(window.random_actions_enabled)
                self.assertFalse(controller.tray_random_actions_action.isChecked())
                self.assertFalse(controller.window_random_actions_action.isChecked())
                self.assertFalse(cfg_store.load().random_actions_enabled)

                engine.set_state("idle")
                _wait_ms(140)
                self.assertEqual(engine.current_state, "idle")
            finally:
                controller.cleanup()
                engine.stop()
                window.close()


class TestSingleVsMultiPetMenuSimplification(V2Phase3BaseTestCase):
    """Verify `切换宠物` submenu hides automatically for 1 pet and shows for >= 2 pets."""

    def test_pet_submenu_visibility_adapts_to_pet_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            app_dir = root / "app"
            bundle_dir = root / "bundle"
            (app_dir / "assets" / "pets").mkdir(parents=True)
            (bundle_dir / "assets" / "pets").mkdir(parents=True)

            shutil.copytree(
                get_pet_dir(DEFAULT_PET_ID),
                bundle_dir / "assets" / "pets" / DEFAULT_PET_ID,
            )
            registry = PetRegistry(app_dir=app_dir, bundle_dir=bundle_dir)
            cfg_store = ConfigStore(config_path=root / "user_config.json")
            cfg = cfg_store.load()

            pack = registry.load_pet(DEFAULT_PET_ID)
            engine = AnimationEngine(pack)
            window = PetWindow(engine, scale=cfg.scale, auto_sleep_seconds=0)
            controller = TrayController(
                engine=engine,
                window=window,
                config_store=cfg_store,
                config=cfg,
                pet_registry=registry,
                show_notifications=False,
            )
            try:
                # Only 1 exclusive pet -> `切换宠物` submenu hidden cleanly in both menus!
                self.assertEqual(len(registry.list_pets()), 1)
                self.assertFalse(controller.tray_pet_menu_action.isVisible())
                self.assertFalse(controller.window_pet_menu_action.isVisible())

                # All 8 action labels present in dynamic state menu (5 Easter eggs anonymized)
                self.assertEqual(
                    set(controller.window_state_actions.keys()),
                    {
                        "idle",
                        "interact",
                        "sleep",
                        "archery",
                        "sun_umbrella",
                        "bike_fall",
                        "reading",
                        "badminton",
                    },
                )
                self.assertEqual(controller.window_state_actions["idle"].text(), "待机")
                self.assertEqual(controller.window_state_actions["interact"].text(), "互动")
                self.assertEqual(controller.window_state_actions["sleep"].text(), "睡觉")
                self.assertEqual(controller.window_state_actions["archery"].text(), "彩蛋1")
                self.assertEqual(controller.window_state_actions["sun_umbrella"].text(), "彩蛋2")
                self.assertEqual(controller.window_state_actions["bike_fall"].text(), "彩蛋3")
                self.assertEqual(controller.window_state_actions["reading"].text(), "彩蛋4")
                self.assertEqual(controller.window_state_actions["badminton"].text(), "彩蛋5")

                # Add a 2nd pet -> `切换宠物` submenu automatically becomes visible in both menus!
                shutil.copytree(
                    get_pet_dir(DEFAULT_PET_ID),
                    app_dir / "assets" / "pets" / "second_pet",
                )
                second_manifest_path = app_dir / "assets" / "pets" / "second_pet" / "manifest.json"
                second_manifest = json.loads(second_manifest_path.read_text(encoding="utf-8-sig"))
                second_manifest["name"] = "Second Pet"
                second_manifest_path.write_text(
                    json.dumps(second_manifest, ensure_ascii=False), encoding="utf-8"
                )

                controller.refresh_pet_menu()
                self.assertEqual(len(registry.list_pets()), 2)
                self.assertTrue(controller.tray_pet_menu_action.isVisible())
                self.assertTrue(controller.window_pet_menu_action.isVisible())
                self.assertEqual(
                    set(controller.tray_pet_actions.keys()),
                    {"default", "second_pet"},
                )
            finally:
                controller.cleanup()
                engine.stop()
                window.close()


class TestSpeechBubbleAndDialogueStore(V2Phase3BaseTestCase):
    """Verify DialogueStore parsing, upper-right bubble tracking, idle popup, and hot-reload."""

    def test_dialogue_store_loading_formats_and_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            missing = DialogueStore(dialogues_path=root / "missing.json")
            self.assertEqual(missing.load_idle_lines(), ())

            bad_json = root / "bad.json"
            bad_json.write_text("{broken", encoding="utf-8")
            self.assertEqual(DialogueStore(dialogues_path=bad_json).load_idle_lines(), ())

            empty_obj = root / "empty.json"
            empty_obj.write_text('{"idle": []}', encoding="utf-8")
            self.assertEqual(DialogueStore(dialogues_path=empty_obj).load_idle_lines(), ())

            dict_file = root / "dict_lines.json"
            dict_file.write_text(
                json.dumps({"idle": [" 你好呀 ", "", "   ", "该休息一下啦~"]}, ensure_ascii=False),
                encoding="utf-8",
            )
            self.assertEqual(
                DialogueStore(dialogues_path=dict_file).load_idle_lines(),
                ("你好呀", "该休息一下啦~"),
            )

            list_file = root / "list_lines.json"
            list_file.write_text(
                json.dumps(["早安！", 123, "喝杯水吧"], ensure_ascii=False),
                encoding="utf-8",
            )
            self.assertEqual(
                DialogueStore(dialogues_path=list_file).load_idle_lines(),
                ("早安！", "喝杯水吧"),
            )

    def test_idle_placeholder_popup_upper_right_tracking_and_sleep_hide(self) -> None:
        pack = AssetLoader.load(DEFAULT_PET_ID)
        engine = AnimationEngine(pack)
        window = PetWindow(
            engine,
            scale=3,
            auto_sleep_seconds=0,
            random_actions_enabled=False,
            idle_dialogues=(),
            speech_interval_range_ms=(45, 45),
            speech_display_duration_ms=140,
            speech_trigger_probability=1.0,
            rng=random.Random(11),
        )
        try:
            window.move(320, 320)
            window.show()
            QApplication.processEvents()

            # Wait for idle random timer to pop up placeholder bubble
            _wait_ms(85)
            bubble = window.speech_bubble
            self.assertTrue(bubble.isVisible())
            self.assertTrue(bubble.is_placeholder)
            self.assertEqual(bubble.current_text, PLACEHOLDER_DIALOGUE_TEXT)

            # Bubble sits to the upper-right of the character center
            pet_center = window.pos() + QPoint(window.width() // 2, window.height() // 2)
            bubble_center = bubble.pos() + QPoint(bubble.width() // 2, bubble.height() // 2)
            self.assertGreater(bubble_center.x(), pet_center.x())
            self.assertLess(bubble_center.y(), pet_center.y())

            # Moving pet drags the speech bubble along by the exact delta
            before_bubble_pos = bubble.pos()
            window.move(window.pos() + QPoint(40, 25))
            QApplication.processEvents()
            self.assertEqual(bubble.pos(), before_bubble_pos + QPoint(40, 25))

            # Toggling always-on-top syncs cleanly to speech bubble
            window.set_always_on_top(False)
            self.assertFalse(bubble.always_on_top)
            window.set_always_on_top(True)
            self.assertTrue(bubble.always_on_top)

            # Auto-hide timer hides bubble cleanly after dwell duration
            _wait_ms(180)
            self.assertFalse(bubble.isVisible())

            # Manually showing bubble and entering `sleep` immediately hides it
            self.assertTrue(window.show_speech_bubble("测试一下", duration_ms=5000))
            self.assertTrue(bubble.isVisible())
            self.assertFalse(bubble.is_placeholder)
            self.assertEqual(bubble.current_text, "测试一下")

            engine.set_state("sleep")
            self.assertFalse(bubble.isVisible())
        finally:
            engine.stop()
            window.close()

    def test_tray_reload_hot_updates_idle_dialogues_without_repeating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            cfg_store = ConfigStore(config_path=root / "user_config.json")
            cfg = cfg_store.load()
            dlg_path = root / "dialogues.json"
            dlg_path.write_text('{"idle": []}', encoding="utf-8")
            dlg_store = DialogueStore(dialogues_path=dlg_path)

            pet_copy = root / "pet_copy"
            shutil.copytree(get_pet_dir(DEFAULT_PET_ID), pet_copy)
            pack = AssetLoader.load_from_dir(pet_copy, pet_id=DEFAULT_PET_ID)
            engine = AnimationEngine(pack)
            window = PetWindow(
                engine,
                scale=3,
                auto_sleep_seconds=0,
                random_actions_enabled=False,
                idle_dialogues=dlg_store.load_idle_lines(),
                rng=random.Random(21),
            )
            controller = TrayController(
                engine=engine,
                window=window,
                config_store=cfg_store,
                config=cfg,
                dialogue_store=dlg_store,
                pet_dir_override=pet_copy,
                show_notifications=False,
            )
            try:
                self.assertEqual(window.idle_dialogues, ())

                # User later adds lines into dialogues.json and hits hot-reload
                dlg_path.write_text(
                    json.dumps({"idle": ["第一句台词", "第二句台词"]}, ensure_ascii=False),
                    encoding="utf-8",
                )
                ok, msg = controller.reload_assets()
                self.assertTrue(ok, msg=msg)
                self.assertEqual(window.idle_dialogues, ("第一句台词", "第二句台词"))

                spoken: list[str] = []
                for _ in range(6):
                    self.assertTrue(window.show_speech_bubble())
                    spoken.append(window.speech_bubble.current_text)
                self.assertEqual(set(spoken), {"第一句台词", "第二句台词"})
                for i in range(1, len(spoken)):
                    self.assertNotEqual(spoken[i], spoken[i - 1])
            finally:
                controller.cleanup()
                engine.stop()
                window.close()

    def test_idle_duration_menu_presets_persistence_and_always_idle_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            cfg_store = ConfigStore(config_path=root / "user_config.json")
            cfg = cfg_store.load()
            self.assertEqual(cfg.idle_interval_seconds, 5)
            self.assertEqual(cfg.auto_sleep_seconds, 300)

            pack = AssetLoader.load(DEFAULT_PET_ID)
            engine = AnimationEngine(pack)
            window = PetWindow(
                engine,
                scale=cfg.scale,
                auto_sleep_seconds=0,
                random_actions_enabled=cfg.random_actions_enabled,
                idle_interval_seconds=cfg.idle_interval_seconds,
            )
            controller = TrayController(
                engine=engine,
                window=window,
                config_store=cfg_store,
                config=cfg,
                show_notifications=False,
            )
            try:
                expected_presets = (5, 10, 60, 0)
                self.assertEqual(tuple(sec for sec, _ in SUPPORTED_IDLE_INTERVALS), expected_presets)
                self.assertEqual(tuple(controller.window_idle_interval_actions.keys()), expected_presets)
                self.assertEqual(tuple(controller.tray_idle_interval_actions.keys()), expected_presets)
                self.assertTrue(controller.window_idle_interval_actions[5].isChecked())

                # Switch to 10s -> syncs both menus and persists
                controller.window_idle_interval_actions[10].trigger()
                self.assertEqual(window.idle_interval_seconds, 10)
                self.assertTrue(window.random_actions_enabled)
                self.assertTrue(controller.tray_idle_interval_actions[10].isChecked())
                self.assertEqual(cfg_store.load().idle_interval_seconds, 10)

                # Switch to 60s -> syncs both menus and persists
                controller.tray_idle_interval_actions[60].trigger()
                self.assertEqual(window.idle_interval_seconds, 60)
                self.assertTrue(controller.window_idle_interval_actions[60].isChecked())
                self.assertEqual(cfg_store.load().idle_interval_seconds, 60)

                # Switch to 一直待机 (0) -> disables Easter eggs, persists 0 + False
                controller.window_idle_interval_actions[0].trigger()
                self.assertEqual(window.idle_interval_seconds, 0)
                self.assertFalse(window.random_actions_enabled)
                self.assertTrue(controller.tray_idle_interval_actions[0].isChecked())
                self.assertFalse(controller.window_random_actions_action.isChecked())
                reloaded_cfg = cfg_store.load()
                self.assertEqual(reloaded_cfg.idle_interval_seconds, 0)
                self.assertFalse(reloaded_cfg.random_actions_enabled)

                # Switch back to 5s -> re-enables Easter eggs at 5s
                controller.window_idle_interval_actions[5].trigger()
                self.assertEqual(window.idle_interval_seconds, 5)
                self.assertTrue(window.random_actions_enabled)
                self.assertTrue(controller.tray_random_actions_action.isChecked())
                self.assertEqual(cfg_store.load().idle_interval_seconds, 5)
            finally:
                controller.cleanup()
                engine.stop()
                window.close()

    def test_dialogue_completes_inside_idle_and_never_shows_during_animations(self) -> None:
        pack = AssetLoader.load(DEFAULT_PET_ID)
        engine = AnimationEngine(pack)
        window = PetWindow(
            engine,
            scale=3,
            auto_sleep_seconds=0,
            random_actions_enabled=True,
            random_interval_range_ms=(5000, 5000),
            idle_dialogues=("你好呀！",),
            speech_display_duration_ms=140,
            speech_trigger_probability=1.0,
            rng=random.Random(5),
        )
        try:
            window.show()
            QApplication.processEvents()

            # 1. Start dialogue during idle -> typewriter animation starts & reveals progressively
            self.assertTrue(window.show_speech_bubble("你好呀！", duration_ms=120))
            self.assertTrue(window.speech_bubble.isVisible())
            self.assertEqual(window.speech_bubble.visible_text, "你")

            # 2. If random Easter egg fires while dialogue is open, it defers until dialogue closes!
            window._on_random_action_timeout()
            self.assertEqual(engine.current_state, "idle")
            self.assertTrue(window.speech_bubble.isVisible())

            # Wait for dialogue to finish -> bubble closes cleanly and THEN Easter egg starts
            _wait_ms(190)
            self.assertFalse(window.speech_bubble.isVisible())
            self.assertNotEqual(engine.current_state, "idle")

            # 3. During any non-idle animation (`archery`, `interact`), dialogue stays hidden
            engine.set_state("idle")
            self.assertTrue(window.show_speech_bubble("测试", duration_ms=5000))
            self.assertTrue(window.speech_bubble.isVisible())

            engine.set_state("archery")
            self.assertFalse(window.speech_bubble.isVisible())
            window._on_speech_trigger_timeout()
            self.assertFalse(window.speech_bubble.isVisible())

            engine.set_state("interact")
            window._on_speech_trigger_timeout()
            self.assertFalse(window.speech_bubble.isVisible())
        finally:
            engine.stop()
            window.close()

    def test_inactivity_auto_sleep_fires_despite_autonomous_easter_eggs(self) -> None:
        real_pack = AssetLoader.load(DEFAULT_PET_ID)
        fast_states: dict[str, StateAnimation] = {}
        for name, anim in real_pack.states.items():
            if name in {"idle", "interact", "sleep", "archery", "badminton"}:
                fast_states[name] = StateAnimation(
                    name=anim.name,
                    frames=anim.frames[:2],
                    fps=50.0,
                    loop=anim.loop,
                    next_state=anim.next_state,
                    label=anim.label,
                )
        fast_pack = PetAssetPack(
            pet_id="fast_sleep_test",
            name="Fast Sleep",
            frame_size=(72, 72),
            default_state="idle",
            states=fast_states,
            pet_dir=real_pack.pet_dir,
        )
        engine = AnimationEngine(fast_pack)
        window = PetWindow(
            engine,
            auto_sleep_seconds=0,
            random_actions_enabled=True,
            random_interval_range_ms=(50, 50),
            auto_wake_range_ms=(5000, 5000),
            rng=random.Random(13),
        )
        history: list[str] = []
        engine.state_changed.connect(history.append)
        try:
            engine.start()
            window.set_auto_sleep_ms(160)
            _wait_ms(320)
            self.assertIn("sleep", history, msg=f"Inactivity auto-sleep did not trigger: {history}")
        finally:
            engine.stop()
            window.close()

    def test_speech_frequency_menu_presets_persistence_and_off_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            cfg_store = ConfigStore(config_path=root / "user_config.json")
            cfg = cfg_store.load()
            self.assertEqual(cfg.speech_frequency, "medium")

            # Invalid value in config safely falls back to `medium`
            (root / "user_config.json").write_text(
                json.dumps({"speech_frequency": "turbo"}), encoding="utf-8"
            )
            self.assertEqual(cfg_store.load().speech_frequency, "medium")

            pack = AssetLoader.load(DEFAULT_PET_ID)
            engine = AnimationEngine(pack)
            window = PetWindow(
                engine,
                scale=3,
                auto_sleep_seconds=0,
                random_actions_enabled=False,
                speech_frequency=cfg.speech_frequency,
            )
            controller = TrayController(
                engine=engine,
                window=window,
                config_store=cfg_store,
                config=cfg,
                show_notifications=False,
            )
            try:
                expected_keys = ("high", "medium", "low", "off")
                self.assertEqual(tuple(k for k, _ in SUPPORTED_SPEECH_FREQUENCIES), expected_keys)
                self.assertEqual(tuple(controller.window_speech_frequency_actions.keys()), expected_keys)
                self.assertEqual(tuple(controller.tray_speech_frequency_actions.keys()), expected_keys)
                self.assertTrue(controller.window_speech_frequency_actions["medium"].isChecked())

                # Verify preset probabilities strictly decrease: high > medium > low > off
                self.assertGreater(
                    SPEECH_FREQUENCY_PRESETS["high"][0], SPEECH_FREQUENCY_PRESETS["medium"][0]
                )
                self.assertGreater(
                    SPEECH_FREQUENCY_PRESETS["medium"][0], SPEECH_FREQUENCY_PRESETS["low"][0]
                )
                self.assertEqual(SPEECH_FREQUENCY_PRESETS["off"][0], 0.0)

                # Switch to `high` via window menu -> syncs tray & persists
                controller.window_speech_frequency_actions["high"].trigger()
                self.assertEqual(window.speech_frequency, "high")
                self.assertTrue(window.speech_enabled)
                self.assertTrue(controller.tray_speech_frequency_actions["high"].isChecked())
                self.assertEqual(cfg_store.load().speech_frequency, "high")

                # Switch to `low` via tray menu -> syncs window & persists
                controller.tray_speech_frequency_actions["low"].trigger()
                self.assertEqual(window.speech_frequency, "low")
                self.assertTrue(controller.window_speech_frequency_actions["low"].isChecked())
                self.assertEqual(cfg_store.load().speech_frequency, "low")

                # Show a bubble, then switch to `off` -> hides bubble & blocks idle popups
                window.show()
                QApplication.processEvents()
                self.assertTrue(window.show_speech_bubble("测试", duration_ms=5000))
                self.assertTrue(window.speech_bubble.isVisible())

                controller.window_speech_frequency_actions["off"].trigger()
                self.assertEqual(window.speech_frequency, "off")
                self.assertFalse(window.speech_enabled)
                self.assertFalse(window.speech_bubble.isVisible())
                self.assertTrue(controller.tray_speech_frequency_actions["off"].isChecked())
                self.assertEqual(cfg_store.load().speech_frequency, "off")

                window._on_speech_trigger_timeout()
                self.assertFalse(window.speech_bubble.isVisible())
            finally:
                controller.cleanup()
                engine.stop()
                window.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
