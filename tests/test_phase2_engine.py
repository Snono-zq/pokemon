"""Phase 2 automated unit tests for asset loading, animation engine, and pixel rendering.

Uses only the Python standard library (`unittest`) + PySide6.

Run from `pixel_desktop_pet/`:
    python -B -m unittest tests/test_phase2_engine.py -v
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from PySide6.QtCore import QEventLoop, QSize, Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication

# Ensure `pixel_desktop_pet/` is importable regardless of working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.animation_engine import AnimationEngine  # noqa: E402
from src.asset_loader import AssetLoader, AssetLoadError, PetAssetPack, StateAnimation  # noqa: E402
from src.asset_protocol import DEFAULT_PET_ID, REQUIRED_STATES, get_pet_dir  # noqa: E402
from src.pet_window import PetWindow  # noqa: E402


def _extract_rgba_pixels(image: QImage) -> list[tuple[int, int, int, int]]:
    """Convert `QImage` to RGBA8888 and return all pixel tuples."""
    rgba = image.convertToFormat(QImage.Format.Format_RGBA8888)
    pixels: list[tuple[int, int, int, int]] = []
    for y in range(rgba.height()):
        for x in range(rgba.width()):
            color = rgba.pixelColor(x, y)
            pixels.append((color.red(), color.green(), color.blue(), color.alpha()))
    return pixels


class Phase2BaseTestCase(unittest.TestCase):
    """Base test case ensuring a shared `QApplication` instance exists."""

    app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        if isinstance(existing, QApplication):
            cls.app = existing
        else:
            cls.app = QApplication([sys.argv[0]])


class TestAssetLoader(Phase2BaseTestCase):
    """Verify protocol-compliant asset loading and strict error reporting."""

    def test_load_default_pet_pack_success(self) -> None:
        pack = AssetLoader.load(DEFAULT_PET_ID)

        self.assertEqual(pack.pet_id, "default")
        self.assertEqual(pack.name, "黑发白衬衣眼镜娘 (专属像素桌宠)")
        self.assertEqual(pack.frame_size, (72, 72))
        self.assertEqual(pack.default_state, "idle")

        expected_counts = {
            "idle": 7,
            "interact": 8,
            "sleep": 6,
            "archery": 8,
            "sun_umbrella": 8,
            "bike_fall": 10,
            "reading": 8,
            "badminton": 8,
        }
        self.assertEqual(set(pack.states.keys()), set(expected_counts.keys()))
        for state_name, count in expected_counts.items():
            state_anim = pack.get_state(state_name)
            self.assertEqual(state_anim.frame_count, count)
            for pixmap in state_anim.frames:
                self.assertFalse(pixmap.isNull())
                self.assertEqual(pixmap.size(), QSize(72, 72))

        self.assertEqual(pack.get_state("idle").fps, 7.0)
        self.assertTrue(pack.get_state("idle").loop)
        self.assertIsNone(pack.get_state("idle").next_state)

        self.assertEqual(pack.get_state("interact").fps, 9.0)
        self.assertFalse(pack.get_state("interact").loop)
        self.assertEqual(pack.get_state("interact").next_state, "idle")

        self.assertEqual(pack.get_state("sleep").fps, 3.0)
        self.assertTrue(pack.get_state("sleep").loop)
        self.assertIsNone(pack.get_state("sleep").next_state)

    def test_missing_pet_directory_raises_asset_load_error(self) -> None:
        with self.assertRaises(AssetLoadError) as ctx:
            AssetLoader.load("nonexistent_pet_xyz")
        self.assertIn("does not exist", str(ctx.exception))

    def test_missing_manifest_raises_asset_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(AssetLoadError) as ctx:
                AssetLoader.load_from_dir(Path(tmp_dir))
            self.assertIn("missing manifest", str(ctx.exception))

    def test_corrupted_manifest_json_raises_asset_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pet_dir = Path(tmp_dir)
            (pet_dir / "manifest.json").write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(AssetLoadError) as ctx:
                AssetLoader.load_from_dir(pet_dir)
            self.assertIn("Malformed JSON", str(ctx.exception))

    def test_missing_required_state_raises_asset_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pet_dir = Path(tmp_dir) / "broken_pet"
            shutil.copytree(get_pet_dir(DEFAULT_PET_ID), pet_dir)
            manifest_path = pet_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            del manifest["states"]["sleep"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaises(AssetLoadError) as ctx:
                AssetLoader.load_from_dir(pet_dir)
            self.assertIn("missing required state 'sleep'", str(ctx.exception))

    def test_invalid_next_state_raises_asset_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pet_dir = Path(tmp_dir) / "bad_next_pet"
            shutil.copytree(get_pet_dir(DEFAULT_PET_ID), pet_dir)
            manifest_path = pet_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["states"]["interact"]["next_state"] = "ghost_state"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaises(AssetLoadError) as ctx:
                AssetLoader.load_from_dir(pet_dir)
            self.assertIn("non-existent state", str(ctx.exception))

    def test_empty_state_directory_raises_asset_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pet_dir = Path(tmp_dir) / "empty_state_pet"
            shutil.copytree(get_pet_dir(DEFAULT_PET_ID), pet_dir)
            for png in (pet_dir / "sleep").glob("*.png"):
                png.unlink()

            with self.assertRaises(AssetLoadError) as ctx:
                AssetLoader.load_from_dir(pet_dir)
            self.assertIn("no protocol PNG frames", str(ctx.exception))

    def test_corrupted_png_frame_raises_asset_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pet_dir = Path(tmp_dir) / "corrupt_png_pet"
            shutil.copytree(get_pet_dir(DEFAULT_PET_ID), pet_dir)
            (pet_dir / "idle" / "frame_00.png").write_bytes(b"not a real png")

            with self.assertRaises(AssetLoadError) as ctx:
                AssetLoader.load_from_dir(pet_dir)
            self.assertIn("failed to decode PNG frame", str(ctx.exception))


class TestAnimationEngine(Phase2BaseTestCase):
    """Verify state looping, non-looping fallback, timer intervals, and hot-reload."""

    def setUp(self) -> None:
        self.pack = AssetLoader.load(DEFAULT_PET_ID)

    def test_looping_states_idle_and_sleep(self) -> None:
        engine = AnimationEngine(self.pack)
        self.assertEqual(engine.current_state, "idle")
        self.assertEqual(engine.current_frame_index, 0)
        self.assertEqual(engine.timer_interval_ms, round(1000.0 / 7.0))

        # Step through 7 full intervals: 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 0
        expected_idle_indices = [1, 2, 3, 4, 5, 6, 0]
        for expected in expected_idle_indices:
            engine._on_timeout()
            self.assertEqual(engine.current_state, "idle")
            self.assertEqual(engine.current_frame_index, expected)

        # Switch to sleep (3 fps, looping, 6 frames)
        state_events: list[str] = []
        engine.state_changed.connect(state_events.append)
        engine.set_state("sleep")
        self.assertEqual(state_events, ["sleep"])
        self.assertEqual(engine.current_state, "sleep")
        self.assertEqual(engine.current_frame_index, 0)
        self.assertEqual(engine.timer_interval_ms, round(1000.0 / 3.0))

        expected_sleep_indices = [1, 2, 3, 4, 5, 0]
        for expected in expected_sleep_indices:
            engine._on_timeout()
            self.assertEqual(engine.current_state, "sleep")
            self.assertEqual(engine.current_frame_index, expected)

    def test_non_looping_interact_holds_last_frame_then_returns_to_idle(self) -> None:
        engine = AnimationEngine(self.pack)
        state_events: list[str] = []
        frame_events: list[QPixmap] = []
        engine.state_changed.connect(state_events.append)
        engine.frame_changed.connect(frame_events.append)

        engine.set_state("interact")
        self.assertEqual(state_events, ["interact"])
        self.assertEqual(engine.current_state, "interact")
        self.assertEqual(engine.current_frame_index, 0)
        self.assertEqual(engine.timer_interval_ms, round(1000.0 / 9.0))

        # Ticks 1..7 reach the final frame (index 7) and remain in `interact`
        for idx in range(1, 8):
            engine._on_timeout()
            self.assertEqual(engine.current_state, "interact")
            self.assertEqual(engine.current_frame_index, idx)

        # Tick 8 fires after frame 7 has completed one full frame interval -> transitions to idle
        engine._on_timeout()
        self.assertEqual(engine.current_state, "idle")
        self.assertEqual(engine.current_frame_index, 0)
        self.assertEqual(engine.timer_interval_ms, round(1000.0 / 7.0))
        self.assertEqual(state_events, ["interact", "idle"])
        self.assertEqual(len(frame_events), 9)  # frame_0 + 7 advances + idle frame_0

    def test_real_timer_interact_transitions_to_idle_on_event_loop(self) -> None:
        engine = AnimationEngine(self.pack, initial_state="interact")
        transitions: list[str] = []
        loop = QEventLoop()

        def _on_state_changed(state_name: str) -> None:
            transitions.append(state_name)
            if state_name == "idle":
                loop.quit()

        engine.state_changed.connect(_on_state_changed)
        QTimer.singleShot(2500, loop.quit)  # Safety guard

        engine.start()
        loop.exec()
        engine.stop()

        self.assertEqual(transitions, ["idle"])
        self.assertEqual(engine.current_state, "idle")

    def test_non_looping_without_next_state_falls_back_to_default(self) -> None:
        sample_frames = self.pack.get_state("interact").frames[:2]
        custom_pack = PetAssetPack(
            pet_id="synthetic",
            name="Synthetic",
            frame_size=(32, 32),
            default_state="idle",
            states={
                "idle": self.pack.get_state("idle"),
                "interact": StateAnimation(
                    name="interact",
                    frames=sample_frames,
                    fps=10.0,
                    loop=False,
                    next_state=None,
                ),
                "sleep": self.pack.get_state("sleep"),
            },
            pet_dir=self.pack.pet_dir,
        )
        engine = AnimationEngine(custom_pack, initial_state="interact")
        engine._on_timeout()  # index 0 -> 1 (last frame)
        self.assertEqual(engine.current_state, "interact")
        self.assertEqual(engine.current_frame_index, 1)

        engine._on_timeout()  # dwell done -> default_state ("idle")
        self.assertEqual(engine.current_state, "idle")
        self.assertEqual(engine.current_frame_index, 0)

    def test_reload_assets_continues_smoothly(self) -> None:
        engine = AnimationEngine(self.pack, initial_state="sleep")
        frame_events: list[QPixmap] = []
        engine.frame_changed.connect(frame_events.append)

        engine.start()
        self.assertTrue(engine.is_running)
        engine._on_timeout()
        self.assertEqual(engine.current_frame_index, 1)

        reloaded_pack = AssetLoader.load(DEFAULT_PET_ID)
        engine.reload_assets(reloaded_pack)

        self.assertIs(engine.pet_pack, reloaded_pack)
        self.assertEqual(engine.current_state, "sleep")
        self.assertEqual(engine.current_frame_index, 0)
        self.assertTrue(engine.is_running)
        self.assertGreaterEqual(len(frame_events), 2)

        engine._on_timeout()
        self.assertEqual(engine.current_frame_index, 1)
        engine.stop()


class TestPetWindow(Phase2BaseTestCase):
    """Verify window flags, translucent properties, sizing, and exact pixel sharpness."""

    def setUp(self) -> None:
        self.pack = AssetLoader.load(DEFAULT_PET_ID)
        self.engine = AnimationEngine(self.pack)
        self.window = PetWindow(self.engine, scale=4)

    def tearDown(self) -> None:
        self.engine.stop()
        self.window.close()

    def test_window_flags_translucent_and_scaling_geometry(self) -> None:
        flags = self.window.windowFlags()
        self.assertTrue(bool(flags & Qt.WindowType.FramelessWindowHint))
        self.assertTrue(bool(flags & Qt.WindowType.WindowStaysOnTopHint))
        self.assertTrue(bool(flags & Qt.WindowType.Tool))
        self.assertTrue(self.window.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))

        base_w, base_h = self.pack.frame_size
        self.assertEqual(self.window.scale, 4)
        self.assertEqual(self.window.size(), QSize(base_w * 4, base_h * 4))

        self.window.set_scale(3)
        self.assertEqual(self.window.scale, 3)
        self.assertEqual(self.window.size(), QSize(base_w * 3, base_h * 3))

        self.window.set_scale(5)
        self.assertEqual(self.window.scale, 5)
        self.assertEqual(self.window.size(), QSize(base_w * 5, base_h * 5))

        for bad_scale in (0, -1, True):
            with self.assertRaises(ValueError):
                self.window.set_scale(bad_scale)  # type: ignore[arg-type]

        # Toggle always-on-top interface reserved for Phase 3
        self.window.set_always_on_top(False)
        self.assertFalse(self.window.always_on_top)
        self.assertFalse(bool(self.window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint))

        self.window.set_always_on_top(True)
        self.assertTrue(self.window.always_on_top)
        self.assertTrue(bool(self.window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint))

    def test_nearest_neighbor_pixel_sharpness_and_zero_interpolation(self) -> None:
        """Mathematically verify rendered non-transparent colors match the source palette."""
        base_w, base_h = self.pack.frame_size
        for scale in (3, 4):
            self.window.set_scale(scale)
            expected_w = base_w * scale
            expected_h = base_h * scale

            for state_name in REQUIRED_STATES:
                self.engine.set_state(state_name)
                source_image = self.engine.current_pixmap.toImage().convertToFormat(
                    QImage.Format.Format_RGBA8888
                )
                source_pixels = _extract_rgba_pixels(source_image)
                source_opaque_palette = {px for px in source_pixels if px[3] > 0}
                self.assertGreater(len(source_opaque_palette), 0)

                # Render PetWindow via its actual paintEvent onto a transparent target QImage
                rendered = QImage(expected_w, expected_h, QImage.Format.Format_RGBA8888)
                rendered.fill(Qt.GlobalColor.transparent)
                self.window.render(rendered)

                rendered_pixels = _extract_rgba_pixels(rendered)
                rendered_opaque = {px for px in rendered_pixels if px[3] > 0}
                rendered_transparent_count = sum(1 for px in rendered_pixels if px[3] == 0)

                self.assertGreater(rendered_transparent_count, 0)
                self.assertGreater(len(rendered_opaque), 0)
                self.assertTrue(
                    rendered_opaque.issubset(source_opaque_palette),
                    msg=(
                        f"Detected interpolated/anti-aliased colors in state '{state_name}' "
                        f"at scale {scale}: unexpected={rendered_opaque - source_opaque_palette}"
                    ),
                )

                # Verify exact scale x scale nearest-neighbor block replication
                for sy in range(base_h):
                    for sx in range(base_w):
                        src_px = source_pixels[sy * base_w + sx]
                        for dy in range(scale):
                            for dx in range(scale):
                                rx = sx * scale + dx
                                ry = sy * scale + dy
                                self.assertEqual(
                                    rendered_pixels[ry * expected_w + rx],
                                    src_px,
                                    msg=(
                                        f"Pixel mismatch at src=({sx},{sy}) -> dst=({rx},{ry}) "
                                        f"for state '{state_name}', scale={scale}"
                                    ),
                                )

    def test_state_transition_leaves_no_frame_ghosting(self) -> None:
        """Switching from tall `interact` peak frame to low `sleep` leaves upper area transparent."""
        base_w, base_h = self.pack.frame_size
        self.window.set_scale(4)
        self.engine.set_state("interact")
        self.engine._on_timeout()  # frame 1
        self.engine._on_timeout()  # frame 2 (peak jump with sparkle & heart near top)

        canvas = QImage(base_w * 4, base_h * 4, QImage.Format.Format_RGBA8888)
        canvas.fill(Qt.GlobalColor.transparent)
        self.window.render(canvas)

        # Now switch to `sleep` frame_00 (rows 0..15 are 100% transparent in source)
        self.engine.set_state("sleep")
        self.window.render(canvas)

        rgba = canvas.convertToFormat(QImage.Format.Format_RGBA8888)
        for y in range(0, 15 * 4):
            for x in range(base_w * 4):
                self.assertEqual(
                    rgba.pixelColor(x, y).alpha(),
                    0,
                    msg=f"Ghosting residue found at ({x}, {y}) after switching to sleep.",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
