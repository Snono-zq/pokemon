"""V2 Phase 1 automated unit tests for V2 manifest protocol, PetRegistry
(multi-pet discovery & Copy-on-Write), horizontal motion + crisp mirroring,
and TrayController multi-pet switching with dynamic action labels.

Uses only the Python standard library (`unittest`, `tempfile`) + PySide6.

Run from `pixel_desktop_pet/`:
    python -B -m unittest tests/test_v2_phase1_protocol_and_registry.py -v
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QPointF, QSize, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QMouseEvent, QPixmap
from PySide6.QtWidgets import QApplication

# Ensure `pixel_desktop_pet/` is importable regardless of working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.animation_engine import AnimationEngine  # noqa: E402
from src.asset_loader import AssetLoader, AssetLoadError, PetAssetPack, StateAnimation  # noqa: E402
from src.asset_protocol import (  # noqa: E402
    DEFAULT_MOVE_SPEED_PX_PER_SEC,
    DEFAULT_PET_ID,
    V2_SCHEMA_VERSION,
    get_pet_dir,
    is_valid_identifier,
    slugify_identifier,
)
from src.config_store import ConfigStore  # noqa: E402
from src.pet_registry import PetRegistry  # noqa: E402
from src.pet_window import PetWindow  # noqa: E402
from src.tray_controller import TrayController  # noqa: E402


def _make_solid_marker_image(
    size: tuple[int, int] = (32, 32),
    markers: dict[tuple[int, int], tuple[int, int, int, int]] | None = None,
) -> QImage:
    """Create a crisp transparent RGBA8888 `QImage` with specific opaque marker pixels."""
    width, height = size
    img = QImage(width, height, QImage.Format.Format_RGBA8888)
    img.fill(Qt.GlobalColor.transparent)
    if markers is None:
        markers = {(width // 2, height // 2): (255, 128, 0, 255)}
    for (x, y), (r, g, b, a) in markers.items():
        img.setPixelColor(x, y, QColor(r, g, b, a))
    return img


def _extract_rgba_pixels(image: QImage) -> list[tuple[int, int, int, int]]:
    """Convert `QImage` to RGBA8888 and return all pixel tuples."""
    rgba = image.convertToFormat(QImage.Format.Format_RGBA8888)
    pixels: list[tuple[int, int, int, int]] = []
    for y in range(rgba.height()):
        for x in range(rgba.width()):
            color = rgba.pixelColor(x, y)
            pixels.append((color.red(), color.green(), color.blue(), color.alpha()))
    return pixels


def _dispatch_left_mouse(
    window: PetWindow,
    event_type: QEvent.Type,
    global_pos: QPoint,
    *,
    buttons: Qt.MouseButton,
) -> None:
    """Deliver a synthesized Qt6 left-button mouse event to `window`."""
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


class V2Phase1BaseTestCase(unittest.TestCase):
    """Shared base case ensuring `QApplication` is initialized once."""

    app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        if isinstance(existing, QApplication):
            cls.app = existing
        else:
            cls.app = QApplication([sys.argv[0]])


class TestV2ProtocolAndAssetLoader(V2Phase1BaseTestCase):
    """Verify V1/V2 manifest compatibility, optional defaults, validation, and identifiers."""

    def test_identifier_validation_and_slugify(self) -> None:
        for valid in ("default", "pixel_cat", "slime-01", "A1", "walk_left"):
            self.assertTrue(is_valid_identifier(valid), msg=f"Expected valid: {valid!r}")

        for invalid in (
            "",
            " ",
            "../evil",
            "a/b",
            "a\\b",
            ".hidden",
            "has space",
            "CON",
            "nul",
            "COM1",
            "LPT9",
            "a" * 65,
            123,
        ):
            self.assertFalse(is_valid_identifier(invalid), msg=f"Expected invalid: {invalid!r}")

        self.assertEqual(slugify_identifier("  My Cool Cat!  "), "my_cool_cat")
        self.assertEqual(slugify_identifier("CON", fallback="pet"), "pet_con")
        self.assertTrue(is_valid_identifier(slugify_identifier("吃零食!!!", fallback="action")))
        self.assertEqual(slugify_identifier("!!!", fallback="action"), "action")

    def test_v1_manifest_defaults_remain_fully_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            v1_dir = Path(tmp_str) / "legacy_v1_pet"
            for state_name in ("idle", "interact", "sleep"):
                shutil.copytree(get_pet_dir(DEFAULT_PET_ID) / state_name, v1_dir / state_name)
            v1_manifest = {
                "schema_version": "1.0",
                "name": "Legacy V1 Pet",
                "frame_size": [72, 72],
                "default_state": "idle",
                "states": {
                    "idle": {"fps": 6, "loop": True, "next_state": None},
                    "interact": {"fps": 8, "loop": False, "next_state": "idle"},
                    "sleep": {"fps": 3, "loop": True, "next_state": None},
                },
            }
            (v1_dir / "manifest.json").write_text(json.dumps(v1_manifest), encoding="utf-8")

            pack = AssetLoader.load_from_dir(v1_dir, pet_id="legacy_v1_pet")
            self.assertEqual(pack.schema_version, "1.0")
            self.assertEqual(pack.description, "")

            self.assertEqual(pack.get_state("idle").label, "待机")
            self.assertEqual(pack.get_state("interact").label, "互动")
            self.assertEqual(pack.get_state("sleep").label, "睡觉")
            for state_name in ("idle", "interact", "sleep"):
                anim = pack.get_state(state_name)
                self.assertEqual(anim.description, "")
                self.assertEqual(anim.motion, "none")
                self.assertEqual(anim.move_speed, 0.0)

    def test_v2_manifest_custom_actions_and_engine_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            pet_dir = Path(tmp_str) / "v2_pet"
            shutil.copytree(get_pet_dir(DEFAULT_PET_ID), pet_dir)
            shutil.copytree(pet_dir / "idle", pet_dir / "snack")
            shutil.copytree(pet_dir / "idle", pet_dir / "patrol_walk")

            manifest_path = pet_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            manifest["schema_version"] = V2_SCHEMA_VERSION
            manifest["description"] = "A cheerful orange tabby with V2 custom actions."
            manifest["states"]["snack"] = {
                "fps": 5,
                "loop": False,
                "next_state": "idle",
                "label": "吃零食",
                "description": "Happy snacking",
                "motion": "none",
            }
            manifest["states"]["patrol_walk"] = {
                "fps": 8,
                "loop": True,
                "next_state": None,
                "label": "巡逻散步",
                "motion": "patrol",
                # move_speed intentionally omitted -> defaults to 48.0
            }
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

            pack = AssetLoader.load_from_dir(pet_dir, pet_id="v2_pet")
            self.assertEqual(pack.schema_version, "2.0")
            self.assertEqual(pack.description, "A cheerful orange tabby with V2 custom actions.")

            snack = pack.get_state("snack")
            self.assertEqual(snack.label, "吃零食")
            self.assertEqual(snack.description, "Happy snacking")
            self.assertEqual(snack.motion, "none")
            self.assertEqual(snack.move_speed, 0.0)

            patrol = pack.get_state("patrol_walk")
            self.assertEqual(patrol.label, "巡逻散步")
            self.assertEqual(patrol.motion, "patrol")
            self.assertEqual(patrol.move_speed, DEFAULT_MOVE_SPEED_PX_PER_SEC)

            engine = AnimationEngine(pack)
            self.assertIn("snack", engine.available_states)
            self.assertIn("patrol_walk", engine.available_states)
            self.assertEqual(engine.current_animation.name, "idle")
            engine.set_state("patrol_walk")
            self.assertEqual(engine.current_animation.motion, "patrol")
            self.assertEqual(engine.current_animation.label, "巡逻散步")

    def test_invalid_v2_motion_or_move_speed_raises_asset_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            pet_dir = Path(tmp_str) / "bad_v2"
            shutil.copytree(get_pet_dir(DEFAULT_PET_ID), pet_dir)
            manifest_path = pet_dir / "manifest.json"

            # Invalid motion enum
            m1 = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            m1["states"]["idle"]["motion"] = "teleport"
            manifest_path.write_text(json.dumps(m1), encoding="utf-8")
            with self.assertRaises(AssetLoadError) as ctx1:
                AssetLoader.load_from_dir(pet_dir)
            self.assertIn("motion", str(ctx1.exception))

            # Negative move_speed
            m2 = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            m2["states"]["idle"]["motion"] = "patrol"
            m2["states"]["idle"]["move_speed"] = -12.5
            manifest_path.write_text(json.dumps(m2), encoding="utf-8")
            with self.assertRaises(AssetLoadError) as ctx2:
                AssetLoader.load_from_dir(pet_dir)
            self.assertIn("move_speed", str(ctx2.exception))

            # Boolean move_speed rejected
            m3 = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            m3["states"]["idle"]["move_speed"] = True
            manifest_path.write_text(json.dumps(m3), encoding="utf-8")
            with self.assertRaises(AssetLoadError):
                AssetLoader.load_from_dir(pet_dir)


class TestPetRegistry(V2Phase1BaseTestCase):
    """Verify multi-pet scanning, external priority, atomic save, and Copy-on-Write."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.app_dir = self.root / "app_writable"
        self.bundle_dir = self.root / "bundle_readonly"
        (self.app_dir / "assets" / "pets").mkdir(parents=True)
        (self.bundle_dir / "assets" / "pets").mkdir(parents=True)

        # Populate bundled default pet
        shutil.copytree(
            get_pet_dir(DEFAULT_PET_ID),
            self.bundle_dir / "assets" / "pets" / DEFAULT_PET_ID,
        )
        self.registry = PetRegistry(app_dir=self.app_dir, bundle_dir=self.bundle_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_minimal_pet_inputs(
        self,
        name: str = "Pixel Slime",
        size: tuple[int, int] = (32, 32),
        marker_rgb: tuple[int, int, int] = (0, 220, 120),
    ) -> tuple[dict[str, object], dict[str, list[QImage]]]:
        manifest = {
            "schema_version": V2_SCHEMA_VERSION,
            "name": name,
            "description": f"{name} description",
            "frame_size": [size[0], size[1]],
            "default_state": "idle",
            "states": {
                "idle": {"fps": 5, "loop": True, "next_state": None, "label": "待机"},
                "interact": {"fps": 8, "loop": False, "next_state": "idle", "label": "开心"},
                "sleep": {"fps": 3, "loop": True, "next_state": None, "label": "打盹"},
            },
        }
        r, g, b = marker_rgb
        frames = [
            _make_solid_marker_image(size, {(2 + i, 2): (r, g, b, 255)}) for i in range(4)
        ]
        return manifest, {"idle": frames, "interact": frames, "sleep": frames}

    def test_list_pets_merges_external_over_bundled_and_skips_corrupted(self) -> None:
        # Add bundled secondary pet `alpha_fox`
        shutil.copytree(
            get_pet_dir(DEFAULT_PET_ID),
            self.bundle_dir / "assets" / "pets" / "alpha_fox",
        )
        fox_manifest = self.bundle_dir / "assets" / "pets" / "alpha_fox" / "manifest.json"
        fox_data = json.loads(fox_manifest.read_text(encoding="utf-8-sig"))
        fox_data["name"] = "Bundled Fox"
        fox_manifest.write_text(json.dumps(fox_data), encoding="utf-8")

        # Add external override for `default`
        shutil.copytree(
            get_pet_dir(DEFAULT_PET_ID),
            self.app_dir / "assets" / "pets" / DEFAULT_PET_ID,
        )
        ext_def_manifest = self.app_dir / "assets" / "pets" / DEFAULT_PET_ID / "manifest.json"
        ext_def_data = json.loads(ext_def_manifest.read_text(encoding="utf-8-sig"))
        ext_def_data["name"] = "External Override Cat"
        ext_def_manifest.write_text(json.dumps(ext_def_data), encoding="utf-8")

        # Add external-only pet `zebra_slime`
        manifest, frames = self._build_minimal_pet_inputs(name="Zebra Slime")
        self.registry.save_pet_pack("zebra_slime", manifest, frames)

        # Add corrupted pet folder that MUST be skipped without crashing
        bad_dir = self.app_dir / "assets" / "pets" / "corrupt_pet"
        bad_dir.mkdir(parents=True)
        (bad_dir / "manifest.json").write_text("{broken json", encoding="utf-8")

        pets = self.registry.list_pets()
        self.assertEqual([p.pet_id for p in pets], ["default", "alpha_fox", "zebra_slime"])
        self.assertEqual(pets[0].name, "External Override Cat")
        self.assertEqual(pets[0].source, "external")
        self.assertEqual(pets[1].name, "Bundled Fox")
        self.assertEqual(pets[1].source, "bundled")
        self.assertEqual(pets[2].name, "Zebra Slime")
        self.assertEqual(pets[2].source, "external")

    def test_save_pet_pack_atomic_and_non_destructive_on_failure(self) -> None:
        manifest, frames = self._build_minimal_pet_inputs(name="Original Slime")
        saved_dir = self.registry.save_pet_pack("slime", manifest, frames)

        # Verify UTF-8 without BOM
        raw_bytes = (saved_dir / "manifest.json").read_bytes()
        self.assertFalse(raw_bytes.startswith(b"\xef\xbb\xbf"))
        loaded = self.registry.load_pet("slime")
        self.assertEqual(loaded.name, "Original Slime")
        self.assertEqual(loaded.get_state("idle").frame_count, 4)

        # Attempt overwrite with wrong frame size -> must fail and preserve Original Slime!
        bad_manifest, bad_frames = self._build_minimal_pet_inputs(name="Broken Update")
        bad_frames["idle"] = [_make_solid_marker_image((16, 16))]
        with self.assertRaises(ValueError):
            self.registry.save_pet_pack("slime", bad_manifest, bad_frames)

        still_intact = self.registry.load_pet("slime")
        self.assertEqual(still_intact.name, "Original Slime")
        self.assertEqual(still_intact.get_state("idle").frame_count, 4)

    def test_upsert_custom_action_triggers_copy_on_write_without_touching_bundle(self) -> None:
        bundled_manifest_path = (
            self.bundle_dir / "assets" / "pets" / DEFAULT_PET_ID / "manifest.json"
        )
        bundled_before = bundled_manifest_path.read_bytes()
        ext_pet_dir = self.app_dir / "assets" / "pets" / DEFAULT_PET_ID
        self.assertFalse(ext_pet_dir.exists())

        default_size = self.registry.load_pet(DEFAULT_PET_ID).frame_size
        action_frames = [
            _make_solid_marker_image(default_size, {(4 + i, 10): (255, 50, 200, 255)})
            for i in range(4)
        ]
        state_meta = {
            "fps": 7,
            "loop": True,
            "next_state": None,
            "label": "巡逻散步",
            "description": "Patrols across the desktop",
            "motion": "patrol",
            "move_speed": 64.0,
        }

        written_state_dir = self.registry.upsert_custom_action(
            DEFAULT_PET_ID,
            "patrol_walk",
            state_meta,
            action_frames,
        )

        # External Copy-on-Write copy created with custom action; bundle untouched!
        self.assertTrue(ext_pet_dir.is_dir())
        self.assertTrue(written_state_dir.is_dir())
        self.assertEqual(bundled_manifest_path.read_bytes(), bundled_before)
        self.assertFalse(
            (self.bundle_dir / "assets" / "pets" / DEFAULT_PET_ID / "patrol_walk").exists()
        )

        # Verify loaded pack reflects V2 custom action cleanly
        reloaded = self.registry.load_pet(DEFAULT_PET_ID)
        self.assertEqual(reloaded.schema_version, V2_SCHEMA_VERSION)
        self.assertIn("patrol_walk", reloaded.states)
        patrol_anim = reloaded.get_state("patrol_walk")
        self.assertEqual(patrol_anim.label, "巡逻散步")
        self.assertEqual(patrol_anim.motion, "patrol")
        self.assertEqual(patrol_anim.move_speed, 64.0)
        self.assertEqual(patrol_anim.frame_count, 4)


class TestPetWindowMotionAndMirroring(V2Phase1BaseTestCase):
    """Verify patrol bouncing, walk_left/walk_right docking, drag pause, and mirror sharpness."""

    def setUp(self) -> None:
        # Build an asymmetric 32x32 sprite so horizontal mirroring is mathematically verifiable
        self.left_color = (220, 40, 60, 255)   # distinct pixel at x=3, y=10
        self.right_color = (40, 180, 240, 255)  # distinct pixel at x=28, y=10
        asym_img = _make_solid_marker_image(
            (32, 32),
            markers={
                (3, 10): self.left_color,
                (28, 10): self.right_color,
                (16, 16): (30, 30, 30, 255),
            },
        )
        asym_pixmap = QPixmap.fromImage(asym_img)
        frames = (asym_pixmap, asym_pixmap, asym_pixmap, asym_pixmap)

        self.pack = PetAssetPack(
            pet_id="motion_pet",
            name="Motion Pet",
            frame_size=(32, 32),
            default_state="idle",
            states={
                "idle": StateAnimation("idle", frames, 6.0, True, None, label="待机"),
                "interact": StateAnimation("interact", frames, 8.0, False, "idle", label="互动"),
                "sleep": StateAnimation("sleep", frames, 3.0, True, None, label="睡觉"),
                "patrol_walk": StateAnimation(
                    "patrol_walk",
                    frames,
                    8.0,
                    True,
                    None,
                    label="巡逻",
                    motion="patrol",
                    move_speed=200.0,
                ),
                "go_left": StateAnimation(
                    "go_left",
                    frames,
                    8.0,
                    True,
                    None,
                    label="左走",
                    motion="walk_left",
                    move_speed=200.0,
                ),
                "go_right": StateAnimation(
                    "go_right",
                    frames,
                    8.0,
                    True,
                    None,
                    label="右走",
                    motion="walk_right",
                    move_speed=200.0,
                ),
            },
            pet_dir=_PROJECT_ROOT,
        )
        self.engine = AnimationEngine(self.pack)
        self.window = PetWindow(self.engine, scale=4, auto_sleep_seconds=0)

    def tearDown(self) -> None:
        self.engine.stop()
        self.window.close()

    def test_patrol_moves_and_bounces_at_both_screen_edges(self) -> None:
        avail = QGuiApplication.primaryScreen().availableGeometry()
        min_x = avail.x()
        max_x = avail.x() + avail.width() - self.window.width()

        # Position near right edge and enter patrol (initial direction = +1 right)
        self.window.move(max_x - 20, avail.y() + 100)
        self.engine.set_state("patrol_walk")
        self.assertTrue(self.window.is_motion_active)
        self.assertEqual(self.window.motion_direction, 1)
        self.assertFalse(self.window.is_mirrored)

        # Step right into right boundary -> clamps to max_x and reverses to -1 (mirrored!)
        self.window.step_motion(dt_seconds=0.2)  # +40px > 20px remaining
        self.assertEqual(self.window.x(), max_x)
        self.assertEqual(self.window.motion_direction, -1)
        self.assertTrue(self.window.is_mirrored)

        # Step left -> actually moves leftward
        self.window.step_motion(dt_seconds=0.25)  # -50px
        self.assertLess(self.window.x(), max_x)
        self.assertEqual(self.window.motion_direction, -1)

        # Position near left edge and step left -> bounces back to +1 (unmirrored!)
        self.window.move(min_x + 15, avail.y() + 100)
        self.window.step_motion(dt_seconds=0.2)  # -40px
        self.assertEqual(self.window.x(), min_x)
        self.assertEqual(self.window.motion_direction, 1)
        self.assertFalse(self.window.is_mirrored)

        # Returning to stationary state stops motion and resets mirroring
        self.engine.set_state("idle")
        self.assertFalse(self.window.is_motion_active)
        self.assertFalse(self.window.is_mirrored)

    def test_walk_left_and_walk_right_dock_at_screen_boundaries(self) -> None:
        avail = QGuiApplication.primaryScreen().availableGeometry()
        min_x = avail.x()
        max_x = avail.x() + avail.width() - self.window.width()

        # walk_left moves left and stops cleanly at min_x
        self.window.move(min_x + 25, avail.y() + 120)
        self.engine.set_state("go_left")
        self.assertTrue(self.window.is_mirrored)
        self.window.step_motion(dt_seconds=0.5)
        self.assertEqual(self.window.x(), min_x)
        self.window.step_motion(dt_seconds=0.5)
        self.assertEqual(self.window.x(), min_x)

        # walk_right moves right and stops cleanly at max_x
        self.window.move(max_x - 25, avail.y() + 120)
        self.engine.set_state("go_right")
        self.assertFalse(self.window.is_mirrored)
        self.window.step_motion(dt_seconds=0.5)
        self.assertEqual(self.window.x(), max_x)
        self.window.step_motion(dt_seconds=0.5)
        self.assertEqual(self.window.x(), max_x)

    def test_mouse_drag_pauses_motion_and_resumes_from_dropped_position(self) -> None:
        avail = QGuiApplication.primaryScreen().availableGeometry()
        start = QPoint(avail.x() + 200, avail.y() + 150)
        self.window.move(start)
        self.engine.set_state("patrol_walk")
        self.assertTrue(self.window.is_motion_active)

        press_pt = start + QPoint(20, 20)
        drag_pt = press_pt + QPoint(40, 10)
        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonPress, press_pt, buttons=Qt.MouseButton.LeftButton
        )
        self.assertFalse(self.window.is_motion_active)

        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseMove, drag_pt, buttons=Qt.MouseButton.LeftButton
        )
        dragged_x = self.window.x()
        # step_motion must be ignored while user is dragging
        self.window.step_motion(dt_seconds=0.5)
        self.assertEqual(self.window.x(), dragged_x)

        _dispatch_left_mouse(
            self.window, QEvent.Type.MouseButtonRelease, drag_pt, buttons=Qt.MouseButton.NoButton
        )
        # Motion resumes cleanly from dropped position (no jump back to start)
        self.assertTrue(self.window.is_motion_active)
        self.window.step_motion(dt_seconds=0.1)  # +20px from dragged_x
        self.assertEqual(self.window.x(), dragged_x + 20)

    def test_horizontal_mirror_rendering_preserves_exact_palette_and_columns(self) -> None:
        scale = 4
        self.window.set_scale(scale)
        source_palette = {self.left_color, self.right_color, (30, 30, 30, 255)}

        # Activate walk_left -> mirrored horizontally
        self.engine.set_state("go_left")
        self.assertTrue(self.window.is_mirrored)

        rendered = QImage(32 * scale, 32 * scale, QImage.Format.Format_RGBA8888)
        rendered.fill(Qt.GlobalColor.transparent)
        self.window.render(rendered)

        pixels = _extract_rgba_pixels(rendered)
        opaque = {px for px in pixels if px[3] > 0}
        self.assertEqual(opaque, source_palette)

        # Source x=3 (left_color) must now appear at mirrored column x' = 31 - 3 = 28
        # Source x=28 (right_color) must now appear at mirrored column x' = 31 - 28 = 3
        rgba = rendered.convertToFormat(QImage.Format.Format_RGBA8888)
        for dy in range(scale):
            for dx in range(scale):
                c_at_28 = rgba.pixelColor(28 * scale + dx, 10 * scale + dy)
                self.assertEqual(
                    (c_at_28.red(), c_at_28.green(), c_at_28.blue(), c_at_28.alpha()),
                    self.left_color,
                )
                c_at_3 = rgba.pixelColor(3 * scale + dx, 10 * scale + dy)
                self.assertEqual(
                    (c_at_3.red(), c_at_3.green(), c_at_3.blue(), c_at_3.alpha()),
                    self.right_color,
                )


class TestTrayControllerMultiPetAndDynamicLabels(V2Phase1BaseTestCase):
    """Verify dynamic action labels, multi-pet menu switching, persistence, and error fallback."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.app_dir = self.root / "app"
        self.bundle_dir = self.root / "bundle"
        (self.app_dir / "assets" / "pets").mkdir(parents=True)
        (self.bundle_dir / "assets" / "pets").mkdir(parents=True)

        shutil.copytree(
            get_pet_dir(DEFAULT_PET_ID),
            self.bundle_dir / "assets" / "pets" / DEFAULT_PET_ID,
        )
        self.registry = PetRegistry(app_dir=self.app_dir, bundle_dir=self.bundle_dir)

        # Add a second 16x16 V2 pet with custom action label
        frames_16 = [
            _make_solid_marker_image((16, 16), {(5 + i, 8): (80, 230, 120, 255)})
            for i in range(4)
        ]
        slime_manifest = {
            "schema_version": V2_SCHEMA_VERSION,
            "name": "Mint Slime",
            "frame_size": [16, 16],
            "default_state": "idle",
            "states": {
                "idle": {"fps": 5, "loop": True, "next_state": None, "label": "发呆"},
                "interact": {"fps": 8, "loop": False, "next_state": "idle", "label": "弹跳"},
                "sleep": {"fps": 3, "loop": True, "next_state": None, "label": "融化睡觉"},
                "snack": {
                    "fps": 6,
                    "loop": False,
                    "next_state": "idle",
                    "label": "吃果冻",
                    "motion": "none",
                },
            },
        }
        self.registry.save_pet_pack(
            "mint_slime",
            slime_manifest,
            {
                "idle": frames_16,
                "interact": frames_16,
                "sleep": frames_16,
                "snack": frames_16,
            },
        )

        # Also add a corrupted pet directory to test failed switch recovery
        broken_dir = self.app_dir / "assets" / "pets" / "broken_buddy"
        broken_dir.mkdir(parents=True)
        (broken_dir / "manifest.json").write_text("{corrupt!", encoding="utf-8")

        self.cfg_store = ConfigStore(config_path=self.root / "user_config.json")
        self.config = self.cfg_store.load()
        self.pack = self.registry.load_pet(DEFAULT_PET_ID)
        self.engine = AnimationEngine(self.pack)
        self.window = PetWindow(self.engine, scale=4, auto_sleep_seconds=0)
        self.controller = TrayController(
            engine=self.engine,
            window=self.window,
            config_store=self.cfg_store,
            config=self.config,
            pet_registry=self.registry,
            show_notifications=False,
        )

    def tearDown(self) -> None:
        self.controller.cleanup()
        self.window.close()
        self._tmp.cleanup()

    def test_switch_pet_updates_menus_labels_window_size_and_persists_config(self) -> None:
        # Initially default cat is checked and mint_slime is listed in both pet submenus
        self.assertEqual(set(self.controller.tray_pet_actions.keys()), {"default", "mint_slime"})
        self.assertEqual(set(self.controller.window_pet_actions.keys()), {"default", "mint_slime"})
        self.assertTrue(self.controller.tray_pet_actions["default"].isChecked())
        self.assertEqual(self.controller.window_state_actions["idle"].text(), "待机")
        base_w, base_h = self.pack.frame_size
        self.assertEqual(self.window.size(), QSize(base_w * 4, base_h * 4))  # 48 * 4 = 192

        switched_events: list[tuple[str, str]] = []
        self.controller.pet_switched.connect(lambda pid, name: switched_events.append((pid, name)))

        ok, msg = self.controller.switch_pet("mint_slime")
        self.assertTrue(ok, msg=msg)
        self.assertEqual(switched_events, [("mint_slime", "Mint Slime")])
        self.assertEqual(self.engine.pet_pack.pet_id, "mint_slime")
        self.assertEqual(self.cfg_store.load().pet_id, "mint_slime")
        self.assertIn("Mint Slime", self.controller.tray_icon.toolTip())

        # Base frame_size changed 32x32 -> 16x16 => window size updates cleanly to 64x64
        self.assertEqual(self.window.size(), QSize(64, 64))

        # Dynamic action menu shows Mint Slime's custom Chinese labels
        self.assertEqual(self.controller.tray_state_actions["idle"].text(), "发呆")
        self.assertEqual(self.controller.tray_state_actions["snack"].text(), "吃果冻")
        self.assertEqual(self.controller.window_state_actions["snack"].text(), "吃果冻")
        self.assertTrue(self.controller.tray_pet_actions["mint_slime"].isChecked())
        self.assertTrue(self.controller.window_pet_actions["mint_slime"].isChecked())

        # Triggering custom action from menu activates it cleanly
        self.controller.window_state_actions["snack"].trigger()
        self.assertEqual(self.engine.current_state, "snack")

    def test_switch_to_corrupted_pet_falls_back_gracefully_without_crashing(self) -> None:
        self.engine.start()
        failed_events: list[tuple[str, str]] = []
        self.controller.pet_switch_failed.connect(
            lambda pid, err: failed_events.append((pid, err))
        )

        ok, err_msg = self.controller.switch_pet("broken_buddy")
        self.assertFalse(ok)
        self.assertIn("Malformed JSON", err_msg)
        self.assertEqual(len(failed_events), 1)
        self.assertEqual(failed_events[0][0], "broken_buddy")

        # Previous pet remains active, checked, persisted, and running
        self.assertEqual(self.engine.pet_pack.pet_id, "default")
        self.assertEqual(self.controller.config.pet_id, "default")
        self.assertTrue(self.controller.tray_pet_actions["default"].isChecked())
        self.assertTrue(self.engine.is_running)


if __name__ == "__main__":
    unittest.main(verbosity=2)
