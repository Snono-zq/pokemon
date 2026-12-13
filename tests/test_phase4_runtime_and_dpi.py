"""Phase 4 automated unit tests for PyInstaller frozen-mode path resolution,
external-override asset loading, writable config storage, High-DPI rounding
policy, window icon consistency, and multi-scale pixel sharpness.

Uses only the Python standard library (`unittest`, `unittest.mock`, `tempfile`)
+ PySide6 + Pillow.

Run from `pixel_desktop_pet/`:
    python -B -m unittest tests/test_phase4_runtime_and_dpi.py -v
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage
from PySide6.QtWidgets import QApplication

# Ensure `pixel_desktop_pet/` is importable regardless of working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

def _load_build_exe_module():
    """Load `scripts/build_exe.py` directly by file path (avoids site-packages `scripts` clashes)."""
    build_script_path = _PROJECT_ROOT / "scripts" / "build_exe.py"
    spec = importlib.util.spec_from_file_location("pixel_pet_build_exe", build_script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BUILD_EXE_MOD = _load_build_exe_module()
ICON_SIZES = _BUILD_EXE_MOD.ICON_SIZES
generate_pixel_ico = _BUILD_EXE_MOD.generate_pixel_ico

from src.animation_engine import AnimationEngine  # noqa: E402
from src.asset_loader import AssetLoader  # noqa: E402
from src.asset_protocol import (  # noqa: E402
    DEFAULT_PET_ID,
    PROJECT_ROOT,
    REQUIRED_STATES,
    compute_headshot_crop_rect,
    get_app_dir,
    get_bundle_dir,
    get_pet_dir,
    is_frozen,
    resolve_pet_dir,
)
from src.config_store import ConfigStore, UserConfig  # noqa: E402
from src.main import configure_high_dpi_policy  # noqa: E402
from src.pet_window import PetWindow  # noqa: E402


def _extract_rgba_pixels(image: QImage) -> list[tuple[int, int, int, int]]:
    """Return every `(r, g, b, a)` pixel tuple from an RGBA8888 `QImage`."""
    rgba = image.convertToFormat(QImage.Format.Format_RGBA8888)
    result: list[tuple[int, int, int, int]] = []
    for y in range(rgba.height()):
        for x in range(rgba.width()):
            color = rgba.pixelColor(x, y)
            result.append((color.red(), color.green(), color.blue(), color.alpha()))
    return result


class Phase4BaseTestCase(unittest.TestCase):
    """Base test case applying High-DPI policy before `QApplication` creation."""

    app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        configure_high_dpi_policy()
        existing = QApplication.instance()
        if isinstance(existing, QApplication):
            cls.app = existing
        else:
            cls.app = QApplication([sys.argv[0]])


class TestFrozenModePathResolution(Phase4BaseTestCase):
    """Verify frozen vs dev path resolution, external-first loading, and config path."""

    def test_development_mode_defaults(self) -> None:
        self.assertFalse(is_frozen())
        self.assertEqual(get_app_dir(), PROJECT_ROOT)
        self.assertEqual(get_bundle_dir(), PROJECT_ROOT)
        self.assertEqual(ConfigStore().config_path, PROJECT_ROOT / "user_config.json")

    def test_frozen_mode_bundled_fallback_then_external_override(self) -> None:
        source_default_dir = get_pet_dir(DEFAULT_PET_ID)

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_root = Path(tmp_str)
            exe_dir = tmp_root / "portable_app"
            meipass_dir = tmp_root / "_MEI_temp"
            exe_dir.mkdir(parents=True)
            meipass_dir.mkdir(parents=True)

            # Prepare bundled default pet inside fake `_MEIPASS`
            bundled_pet_dir = meipass_dir / "assets" / "pets" / DEFAULT_PET_ID
            shutil.copytree(source_default_dir, bundled_pet_dir)
            bundled_manifest_path = bundled_pet_dir / "manifest.json"
            bundled_manifest = json.loads(bundled_manifest_path.read_text(encoding="utf-8"))
            bundled_manifest["name"] = "Bundled Mochi"
            bundled_manifest_path.write_text(json.dumps(bundled_manifest), encoding="utf-8")

            fake_exe = exe_dir / "PixelDesktopPet.exe"
            with (
                mock.patch.object(sys, "frozen", True, create=True),
                mock.patch.object(sys, "executable", str(fake_exe)),
                mock.patch.object(sys, "_MEIPASS", str(meipass_dir), create=True),
            ):
                self.assertTrue(is_frozen())
                self.assertEqual(get_app_dir(), exe_dir.resolve())
                self.assertEqual(get_bundle_dir(), meipass_dir.resolve())

                # 1. No external override -> falls back cleanly to `_MEIPASS`
                self.assertEqual(resolve_pet_dir(DEFAULT_PET_ID), bundled_pet_dir.resolve())
                bundled_pack = AssetLoader.load(DEFAULT_PET_ID)
                self.assertEqual(bundled_pack.name, "Bundled Mochi")
                self.assertEqual(bundled_pack.pet_dir, bundled_pet_dir.resolve())

                # 2. Place external override beside `.exe` -> external wins over `_MEIPASS`
                external_pet_dir = exe_dir / "assets" / "pets" / DEFAULT_PET_ID
                shutil.copytree(source_default_dir, external_pet_dir)
                ext_manifest_path = external_pet_dir / "manifest.json"
                ext_manifest = json.loads(ext_manifest_path.read_text(encoding="utf-8"))
                ext_manifest["name"] = "External Override Mochi"
                ext_manifest_path.write_text(json.dumps(ext_manifest), encoding="utf-8")

                ext_w, ext_h = ext_manifest["frame_size"]
                marker_img = QImage(ext_w, ext_h, QImage.Format.Format_RGBA8888)
                marker_img.fill(Qt.GlobalColor.transparent)
                marker_color = QColor(255, 0, 255, 255)
                marker_img.setPixelColor(15, 15, marker_color)
                self.assertTrue(
                    marker_img.save(str(external_pet_dir / "idle" / "frame_00.png"), "PNG")
                )

                self.assertEqual(resolve_pet_dir(DEFAULT_PET_ID), external_pet_dir.resolve())
                external_pack = AssetLoader.load(DEFAULT_PET_ID)
                self.assertEqual(external_pack.name, "External Override Mochi")
                self.assertEqual(external_pack.pet_dir, external_pet_dir.resolve())

                frame0_img = (
                    external_pack.get_state("idle")
                    .frames[0]
                    .toImage()
                    .convertToFormat(QImage.Format.Format_RGBA8888)
                )
                self.assertEqual(frame0_img.pixelColor(15, 15), marker_color)

                # 3. ConfigStore defaults to writable `.exe` directory, never `_MEIPASS`
                store = ConfigStore()
                self.assertEqual(store.config_path, exe_dir.resolve() / "user_config.json")
                self.assertNotEqual(store.config_path.parent, meipass_dir.resolve())

                saved_cfg = UserConfig(scale=3, always_on_top=False, position=(200, 150))
                store.save(saved_cfg)
                self.assertTrue((exe_dir / "user_config.json").is_file())
                self.assertFalse((meipass_dir / "user_config.json").exists())
                self.assertEqual(store.load(), saved_cfg)


class TestHighDpiAndPixelCrispness(Phase4BaseTestCase):
    """Verify High-DPI rounding policy, window icon, and palette-exact multi-scale rendering."""

    def test_high_dpi_rounding_policy_configured_in_fresh_process(self) -> None:
        """Verify `configure_high_dpi_policy` sets `RoundPreferFloor` before QApplication."""
        snippet = (
            "from PySide6.QtCore import Qt\n"
            "from PySide6.QtGui import QGuiApplication\n"
            "from PySide6.QtWidgets import QApplication\n"
            "from src.main import configure_high_dpi_policy\n"
            "configure_high_dpi_policy()\n"
            "app = QApplication([])\n"
            "policy = QGuiApplication.highDpiScaleFactorRoundingPolicy()\n"
            "assert policy == Qt.HighDpiScaleFactorRoundingPolicy.RoundPreferFloor, policy\n"
            "print('POLICY_OK:', policy.name)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", snippet],
            cwd=str(_PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("POLICY_OK: RoundPreferFloor", proc.stdout)

    def test_window_icon_and_all_supported_scales_palette_purity(self) -> None:
        pack = AssetLoader.load(DEFAULT_PET_ID)
        base_w, base_h = pack.frame_size
        engine = AnimationEngine(pack)
        window = PetWindow(engine, scale=4, auto_sleep_seconds=0)
        try:
            self.assertFalse(window.windowIcon().isNull())

            for scale in (2, 3, 4, 5):
                window.set_scale(scale)
                expected_w = base_w * scale
                expected_h = base_h * scale
                self.assertEqual(window.size(), QSize(expected_w, expected_h))

                for state_name in pack.states.keys():
                    engine.set_state(state_name)
                    src_pixels = _extract_rgba_pixels(engine.current_pixmap.toImage())
                    src_opaque_palette = {px for px in src_pixels if px[3] > 0}

                    rendered = QImage(expected_w, expected_h, QImage.Format.Format_RGBA8888)
                    rendered.fill(Qt.GlobalColor.transparent)
                    window.render(rendered)

                    rendered_pixels = _extract_rgba_pixels(rendered)
                    rendered_opaque = {px for px in rendered_pixels if px[3] > 0}

                    self.assertGreater(len(rendered_opaque), 0)
                    self.assertTrue(
                        rendered_opaque.issubset(src_opaque_palette),
                        msg=(
                            f"Found unexpected anti-aliased/interpolated colors at scale={scale}, "
                            f"state='{state_name}': {rendered_opaque - src_opaque_palette}"
                        ),
                    )
        finally:
            engine.stop()
            window.close()

    def test_generate_pixel_ico_multi_size_output(self) -> None:
        source_png = get_pet_dir(DEFAULT_PET_ID) / "idle" / "frame_00.png"
        with Image.open(source_png) as src_img:
            bbox = src_img.convert("RGBA").getbbox()
            self.assertIsNotNone(bbox)
            x0, y0, x1, y1 = compute_headshot_crop_rect(bbox, src_img.width, src_img.height)
            self.assertEqual(x1 - x0, y1 - y0)  # square close-up headshot
            self.assertLess(x1 - x0, bbox[2] - bbox[0])  # tighter than full-body sprite
            # Tiny synthetic sprite stays cleanly framed without over-cropping
            tx0, ty0, tx1, ty1 = compute_headshot_crop_rect((10, 10, 14, 14), 32, 32)
            self.assertEqual((tx0, ty0, tx1, ty1), (10, 10, 14, 14))

        with tempfile.TemporaryDirectory() as tmp_str:
            ico_path = Path(tmp_str) / "pet.ico"
            generate_pixel_ico(source_png, ico_path)
            self.assertTrue(ico_path.is_file())
            self.assertGreater(ico_path.stat().st_size, 0)

            with Image.open(ico_path) as ico_img:
                self.assertEqual(ico_img.format, "ICO")
                available_sizes = set(ico_img.info.get("sizes", ()))
                for expected_size in ICON_SIZES:
                    self.assertIn(expected_size, available_sizes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
