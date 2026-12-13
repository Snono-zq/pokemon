"""macOS `.app` bundle builder for Pixel Desktop Pet (run on macOS or GitHub Actions macOS).

Workflow (must be executed on macOS because PyInstaller cannot cross-compile Mach-O / Cocoa):
1. Generates a crisp nearest-neighbor `.icns` app icon from `assets/pets/<pet_id>/idle/frame_00.png`.
2. Builds a standalone `.app` bundle via PyInstaller (`--windowed --onedir`) with
   `assets/pets/<pet_id>/` bundled as built-in `assets/pets/default/`.
3. Patches `Info.plist` with `LSUIElement = True` (menu-bar/floating pet without Dock icon)
   and `NSHighResolutionCapable = True`.
4. Applies ad-hoc `codesign --force --deep --sign -` so Apple Silicon Macs launch cleanly,
   and optionally zips the `.app` for distribution.

Usage on macOS (from `pixel_desktop_pet/`):
    python3 -B scripts/build_mac.py --name PixelDesktopPet --pet-id default --zip
    python3 -B scripts/build_mac.py --name pet_1 --pet-id pet_1 --dist-dir dist_mac/pet_1 --zip
"""

from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Final, Sequence

from PIL import Image

_PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
_SCRIPTS_DIR: Final[Path] = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from src.asset_protocol import (  # noqa: E402
    DEFAULT_PET_ID,
    DEFAULT_STATE,
    compute_headshot_crop_rect,
    format_frame_filename,
)
from build_exe import EXCLUDED_MODULES  # noqa: E402

ICNS_SIZES: Final[tuple[tuple[str, int], ...]] = (
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
)


def _crop_and_square(source_png: Path) -> Image.Image:
    with Image.open(source_png) as raw_img:
        rgba = raw_img.convert("RGBA")
        bbox = rgba.getbbox()
        if bbox is None:
            return rgba
        crop_box = compute_headshot_crop_rect(bbox, rgba.width, rgba.height)
        cropped = rgba.crop(crop_box)
        side = max(cropped.width, cropped.height)
        framed = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        framed.paste(cropped, ((side - cropped.width) // 2, (side - cropped.height) // 2))
        return framed


def generate_pixel_icns(source_png: Path, target_icns: Path) -> Path:
    """Create a crisp nearest-neighbor macOS `.icns` icon using `iconutil` (with Pillow fallback)."""
    if not source_png.is_file():
        raise FileNotFoundError(f"Source sprite PNG not found: {source_png}")

    framed = _crop_and_square(source_png)

    if shutil.which("iconutil"):
        with tempfile.TemporaryDirectory(prefix="pet_iconset_") as tmp_dir:
            iconset_dir = Path(tmp_dir) / "app.iconset"
            iconset_dir.mkdir(parents=True)
            for filename, dim in ICNS_SIZES:
                framed.resize((dim, dim), Image.Resampling.NEAREST).save(iconset_dir / filename)
            res = subprocess.run(
                ["iconutil", "-c", "icns", str(iconset_dir), "-o", str(target_icns)],
                check=False,
            )
            if res.returncode == 0 and target_icns.is_file():
                return target_icns

    # Fallback via Pillow ICNS encoder
    framed.resize((512, 512), Image.Resampling.NEAREST).save(target_icns, format="ICNS")
    return target_icns


def _patch_info_plist(app_bundle: Path) -> None:
    """Configure `LSUIElement=True` (no Dock clutter) and Retina support in `Info.plist`."""
    plist_path = app_bundle / "Contents" / "Info.plist"
    if not plist_path.is_file():
        return
    with plist_path.open("rb") as fp:
        data = plistlib.load(fp)
    data["LSUIElement"] = True
    data["NSHighResolutionCapable"] = True
    with plist_path.open("wb") as fp:
        plistlib.dump(data, fp)


def build_mac_app(
    *,
    name: str = "PixelDesktopPet",
    pet_id: str = DEFAULT_PET_ID,
    dist_dir: Path | None = None,
    make_zip: bool = False,
) -> Path:
    """Build a standalone macOS `.app` bundle (must run on macOS)."""
    if sys.platform != "darwin":
        raise RuntimeError(
            "PyInstaller cannot cross-compile macOS `.app` bundles from Windows/Linux. "
            "Run this script on a Mac, or trigger `.github/workflows/build-macos.yml` on GitHub Actions."
        )

    source_pet_dir = _PROJECT_ROOT / "assets" / "pets" / pet_id
    if not source_pet_dir.is_dir():
        raise FileNotFoundError(f"Source pet assets directory not found: {source_pet_dir}")

    icon_source_png = source_pet_dir / DEFAULT_STATE / format_frame_filename(0)
    resolved_dist = dist_dir if dist_dir is not None else (_PROJECT_ROOT / "dist_mac")
    if not resolved_dist.is_absolute():
        resolved_dist = (_PROJECT_ROOT / resolved_dist).resolve()
    resolved_dist.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="pixel_pet_mac_build_") as tmp_dir_str:
        tmp_root = Path(tmp_dir_str)
        work_dir = tmp_root / "build"
        spec_dir = tmp_root / "spec"
        icns_path = tmp_root / f"{name}.icns"
        launcher_path = tmp_root / "_frozen_entry.py"

        generate_pixel_icns(icon_source_png, icns_path)
        launcher_path.write_text(
            (
                '"""Temporary PyInstaller bootstrap for Pixel Desktop Pet (macOS)."""\n'
                "from src.main import main\n\n"
                'if __name__ == "__main__":\n'
                "    raise SystemExit(main())\n"
            ),
            encoding="utf-8",
        )

        add_data_arg = f"{source_pet_dir}{os.pathsep}assets/pets/{DEFAULT_PET_ID}"
        cmd: list[str] = [
            sys.executable,
            "-B",
            "-m",
            "PyInstaller",
            "--onedir",
            "--windowed",
            "--clean",
            "--noconfirm",
            "--name",
            name,
            "--icon",
            str(icns_path),
            "--paths",
            str(_PROJECT_ROOT),
            "--distpath",
            str(resolved_dist),
            "--workpath",
            str(work_dir),
            "--specpath",
            str(spec_dir),
            "--add-data",
            add_data_arg,
        ]
        for excluded in EXCLUDED_MODULES:
            cmd.extend(["--exclude-module", excluded])
        cmd.append(str(launcher_path))

        print(f"[BUILD-MAC] Running PyInstaller for '{name}.app' (pet='{pet_id}')...")
        result = subprocess.run(cmd, cwd=str(_PROJECT_ROOT), check=False)
        if result.returncode != 0:
            raise RuntimeError(f"PyInstaller failed with exit code {result.returncode}.")

    app_bundle = resolved_dist / f"{name}.app"
    if not app_bundle.is_dir():
        raise FileNotFoundError(f"Expected macOS .app bundle not found: {app_bundle}")

    # Remove the redundant raw onedir folder next to `.app`
    raw_dir = resolved_dist / name
    if raw_dir.is_dir():
        shutil.rmtree(raw_dir, ignore_errors=True)

    _patch_info_plist(app_bundle)

    if shutil.which("codesign"):
        subprocess.run(
            ["codesign", "--force", "--deep", "--sign", "-", str(app_bundle)],
            check=False,
        )

    if make_zip:
        zip_path = resolved_dist / f"{name}-macOS.zip"
        if zip_path.exists():
            zip_path.unlink()
        subprocess.run(
            ["ditto", "-c", "-k", "--keepParent", str(app_bundle), str(zip_path)],
            check=True,
        )
        return zip_path

    return app_bundle


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a standalone macOS .app for Pixel Desktop Pet.")
    parser.add_argument("--name", default="PixelDesktopPet", help="Output .app name (default: PixelDesktopPet).")
    parser.add_argument("--pet-id", default=DEFAULT_PET_ID, help=f"Pet folder under assets/pets/ (default: {DEFAULT_PET_ID}).")
    parser.add_argument("--dist-dir", default=None, help="Output directory (default: dist_mac/).")
    parser.add_argument("--zip", action="store_true", help="Archive the built .app bundle into a distributable .zip.")
    args = parser.parse_args(argv)

    try:
        out_path = build_mac_app(
            name=args.name,
            pet_id=args.pet_id,
            dist_dir=Path(args.dist_dir) if args.dist_dir else None,
            make_zip=args.zip,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"[OK] Built macOS artifact: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
