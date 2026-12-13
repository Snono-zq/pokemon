"""Reproducible PyInstaller build script for Pixel Desktop Pet (Windows `.exe`).

Workflow:
1. Generates a multi-resolution transparent pixel `.ico` (`16..256px`, nearest-neighbor)
   from `assets/pets/default/idle/frame_00.png` inside a temporary build workspace.
2. Packages `src/main.py` via PyInstaller (`--onefile --noconsole` by default, or
   optional `--onedir`) with `assets/pets/default/` bundled as read-only fallback data.
3. Automatically cleans all intermediate artifacts (`build/`, `*.spec`, temporary `.ico`,
   and `__pycache__`), leaving only the final output under `dist/`.

Usage:
    python -B scripts/build_exe.py
    python -B scripts/build_exe.py --onedir
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import shutil
import site
import subprocess
import sys
import tempfile
import venv
from pathlib import Path
from typing import Final, Sequence

from PIL import Image

# Ensure `pixel_desktop_pet/` is importable regardless of working directory.
_PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.asset_protocol import (  # noqa: E402
    DEFAULT_PET_ID,
    DEFAULT_STATE,
    compute_headshot_crop_rect,
    format_frame_filename,
)

DEFAULT_APP_NAME: Final[str] = "PixelDesktopPet"
ICON_SIZES: Final[tuple[tuple[int, int], ...]] = (
    (16, 16),
    (32, 32),
    (48, 48),
    (64, 64),
    (128, 128),
    (256, 256),
)

# Unused heavy libraries / Qt addons excluded to keep the Windows executable lean
# and prevent Anaconda base Qt5/scientific package leaks.
EXCLUDED_MODULES: Final[tuple[str, ...]] = (
    "PIL",
    "tkinter",
    "PyQt5",
    "PyQt6",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "IPython",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2",
    "PySide6.QtQuick3D",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtDesigner",
    "PySide6.QtSql",
    "PySide6.QtBluetooth",
    "PySide6.QtSensors",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSerialPort",
    "PySide6.QtNfc",
    "PySide6.QtRemoteObjects",
    "PySide6.QtWebChannel",
    "PySide6.QtWebSockets",
    "PySide6.QtTest",
    "PySide6.QtHelp",
)


def generate_pixel_ico(source_png: Path, target_ico: Path) -> Path:
    """Create a multi-size crisp nearest-neighbor close-up avatar `.ico` from `source_png`."""
    if not source_png.is_file():
        raise FileNotFoundError(f"Source sprite PNG for icon not found: {source_png}")

    with Image.open(source_png) as raw_img:
        rgba = raw_img.convert("RGBA")
        # Crop tightly around the character's close-up headshot (eyes, glasses, face, collar)
        # so the Windows desktop & Explorer .exe icon is big, crisp, and instantly recognizable.
        bbox = rgba.getbbox()
        if bbox is not None:
            crop_box = compute_headshot_crop_rect(bbox, rgba.width, rgba.height)
            cropped = rgba.crop(crop_box)
            side = max(cropped.width, cropped.height)
            framed = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            framed.paste(
                cropped,
                ((side - cropped.width) // 2, (side - cropped.height) // 2),
            )
            rgba = framed
        resized_images = [
            rgba.resize(size, Image.Resampling.NEAREST) for size in ICON_SIZES
        ]

    # Save largest frame first with explicit pre-resized nearest-neighbor frames appended
    # so Pillow does not apply smooth downscaling between icon resolutions.
    resized_images[-1].save(
        target_ico,
        format="ICO",
        sizes=list(ICON_SIZES),
        append_images=resized_images[:-1],
    )
    return target_ico


def _has_obsolete_pathlib_backport() -> bool:
    """Detect whether the obsolete `pathlib` backport dist is visible (common in Anaconda)."""
    try:
        importlib.metadata.distribution("pathlib")
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def _resolve_pyinstaller_python(tmp_root: Path) -> Path:
    """Return a Python executable free of Anaconda's incompatible `pathlib` backport.

    If the current interpreter exposes the obsolete `pathlib` backport in global
    site-packages, build a lightweight temporary venv excluding system site-packages
    while linking the current user site-packages (where PySide6 & PyInstaller live).
    """
    if not _has_obsolete_pathlib_backport():
        return Path(sys.executable)

    user_site = site.getusersitepackages()
    if not user_site or not Path(user_site).is_dir():
        return Path(sys.executable)

    venv_dir = tmp_root / "build_venv"
    venv.EnvBuilder(with_pip=False).create(venv_dir)
    site_packages = venv_dir / "Lib" / "site-packages"
    if not site_packages.is_dir():
        # Non-Windows fallback layout
        candidates = list((venv_dir / "lib").glob("python*/site-packages"))
        site_packages = candidates[0] if candidates else site_packages
    (site_packages / "user_site.pth").write_text(f"{user_site}\n", encoding="utf-8")

    venv_python = venv_dir / "Scripts" / "python.exe"
    if not venv_python.is_file():
        venv_python = venv_dir / "bin" / "python"
    return venv_python


def _cleanup_intermediate_artifacts(project_root: Path) -> None:
    """Remove any leftover `build/`, `*.spec`, or `__pycache__` inside `project_root`."""
    build_dir = project_root / "build"
    if build_dir.is_dir():
        shutil.rmtree(build_dir, ignore_errors=True)

    for spec_file in project_root.glob("*.spec"):
        if spec_file.is_file():
            spec_file.unlink(missing_ok=True)

    for pycache_dir in project_root.rglob("__pycache__"):
        if pycache_dir.is_dir():
            shutil.rmtree(pycache_dir, ignore_errors=True)


def build_executable(
    *,
    name: str = DEFAULT_APP_NAME,
    onedir: bool = False,
    pet_id: str = DEFAULT_PET_ID,
    dist_dir: Path | None = None,
) -> Path:
    """Run PyInstaller to produce `<dist_dir>/<name>.exe` (or `<dist_dir>/<name>/`) cleanly.

    The selected `assets/pets/<pet_id>/` pack is bundled as the executable's built-in
    `assets/pets/default/` fallback so each built `.exe` launches standalone and isolated.
    """
    source_pet_dir = _PROJECT_ROOT / "assets" / "pets" / pet_id
    if not source_pet_dir.is_dir():
        raise FileNotFoundError(
            f"Source pet assets directory not found: {source_pet_dir}."
        )

    icon_source_png = source_pet_dir / DEFAULT_STATE / format_frame_filename(0)
    resolved_dist_dir = (
        dist_dir if dist_dir is not None else (_PROJECT_ROOT / "dist")
    )
    if not resolved_dist_dir.is_absolute():
        resolved_dist_dir = (_PROJECT_ROOT / resolved_dist_dir).resolve()
    resolved_dist_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="pixel_pet_build_") as tmp_dir_str:
        tmp_root = Path(tmp_dir_str)
        work_dir = tmp_root / "build"
        spec_dir = tmp_root / "spec"
        ico_path = tmp_root / f"{name}.ico"
        launcher_path = tmp_root / "_frozen_entry.py"

        generate_pixel_ico(icon_source_png, ico_path)

        launcher_path.write_text(
            (
                '"""Temporary PyInstaller bootstrap for Pixel Desktop Pet."""\n'
                "from src.main import main\n\n"
                'if __name__ == "__main__":\n'
                "    raise SystemExit(main())\n"
            ),
            encoding="utf-8",
        )

        add_data_arg = f"{source_pet_dir}{os.pathsep}assets/pets/{DEFAULT_PET_ID}"
        mode_flag = "--onedir" if onedir else "--onefile"
        build_python = _resolve_pyinstaller_python(tmp_root)

        cmd: list[str] = [
            str(build_python),
            "-B",
            "-m",
            "PyInstaller",
            mode_flag,
            "--noconsole",
            "--clean",
            "--noconfirm",
            "--name",
            name,
            "--icon",
            str(ico_path),
            "--paths",
            str(_PROJECT_ROOT),
            "--distpath",
            str(resolved_dist_dir),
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

        print(
            f"[BUILD] Running PyInstaller ({mode_flag}, --noconsole) "
            f"for '{name}' (pet='{pet_id}')..."
        )
        result = subprocess.run(cmd, cwd=str(_PROJECT_ROOT), check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"PyInstaller failed with exit code {result.returncode}."
            )

    _cleanup_intermediate_artifacts(_PROJECT_ROOT)

    output_path = (
        resolved_dist_dir / name / f"{name}.exe"
        if onedir
        else resolved_dist_dir / f"{name}.exe"
    )
    if not output_path.is_file():
        raise FileNotFoundError(f"Expected built executable not found: {output_path}")
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for building the Windows executable."""
    parser = argparse.ArgumentParser(
        description="Build a standalone Windows .exe for Pixel Desktop Pet via PyInstaller."
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_APP_NAME,
        help=f"Output executable name without extension (default: {DEFAULT_APP_NAME}).",
    )
    parser.add_argument(
        "--pet-id",
        default=DEFAULT_PET_ID,
        help=f"Source pet folder under assets/pets/ to embed as built-in default (default: {DEFAULT_PET_ID}).",
    )
    parser.add_argument(
        "--dist-dir",
        default=None,
        help="Optional output directory (default: dist/).",
    )
    parser.add_argument(
        "--onedir",
        action="store_true",
        help="Build an unpacked directory distribution instead of a single --onefile .exe.",
    )
    args = parser.parse_args(argv)

    try:
        exe_path = build_executable(
            name=args.name,
            onedir=args.onedir,
            pet_id=args.pet_id,
            dist_dir=Path(args.dist_dir) if args.dist_dir else None,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Build failed: {exc}", file=sys.stderr)
        _cleanup_intermediate_artifacts(_PROJECT_ROOT)
        return 1

    size_bytes = exe_path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    print(f"[OK] Built executable: {exe_path.relative_to(_PROJECT_ROOT)}")
    print(f"     Size: {size_bytes:,} bytes ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
