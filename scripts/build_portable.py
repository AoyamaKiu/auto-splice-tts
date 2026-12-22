"""Build a portable Windows onedir bundle for Huozi TTS using PyInstaller."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENTRY_SCRIPT = PROJECT_ROOT / "src" / "huozi" / "desktop_app.py"
UI_DIR = PROJECT_ROOT / "src" / "huozi" / "ui"
DEFAULT_DIST_DIR = PROJECT_ROOT / "dist" / "portable"
DEFAULT_BUILD_DIR = PROJECT_ROOT / "build" / "portable"
APP_NAME = "HuoziTTS"

EXCLUDED_MODULES = [
    "torch",
    "torchaudio",
    "torchvision",
    "transformers",
    "scipy",
    "matplotlib",
    "pandas",
    "sklearn",
    "cv2",
    "onnxruntime",
    "librosa",
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "tkinter",
]

README_TEXT = """活字印刷 · Huozi TTS 便携版
==========================

启动方式：
1. 将语音包压缩包（如 zimin_v1.huozi.zip）放入本目录的 voicepacks/ 或启动后直接拖入窗口导入。
2. 双击 HuoziTTS.exe 即可启动桌面应用。
3. 命令行参数（可选）：
   - 无窗口仅启动本地 API：HuoziTTS.exe --headless --port 8765
   - 使用系统浏览器打开：HuoziTTS.exe --browser
   - 指定语音包目录：HuoziTTS.exe --voicepacks-dir D:\\path\\to\\voicepacks
   - 本地接口文档：http://127.0.0.1:8765/api/openapi.json
"""


def build_pyinstaller_cmd(
    out_dir: Path,
    work_dir: Path,
    console: bool = False,
) -> list[str]:
    sep = ";" if sys.platform.startswith("win") else ":"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        APP_NAME,
        "--distpath",
        str(out_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
        "--paths",
        str(PROJECT_ROOT),
        "--add-data",
        f"{UI_DIR}{sep}src/huozi/ui",
        "--collect-all",
        "soundfile",
        "--collect-data",
        "pypinyin",
    ]
    if not console:
        cmd.append("--noconsole")
    for mod in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ENTRY_SCRIPT))
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Huozi TTS Windows portable package via PyInstaller.")
    parser.add_argument("--dist-dir", type=Path, default=DEFAULT_DIST_DIR, help="Output dist directory.")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_BUILD_DIR, help="PyInstaller work/spec directory.")
    parser.add_argument("--console", action="store_true", help="Keep console window visible for debugging.")
    parser.add_argument("--dry-run", action="store_true", help="Print the PyInstaller command without executing it.")
    args = parser.parse_args()

    out_dir = args.dist_dir.resolve()
    work_dir = args.work_dir.resolve()
    bundle_dir = out_dir / APP_NAME
    cmd = build_pyinstaller_cmd(out_dir=out_dir, work_dir=work_dir, console=args.console)

    if args.dry_run:
        print("DRY RUN — PyInstaller command:")
        print(" ".join(f'"{c}"' if " " in c else c for c in cmd))
        print(f"Post-build actions:")
        print(f"  1. Create empty directory: {bundle_dir / 'voicepacks'}")
        print(f"  2. Write startup guide:    {bundle_dir / 'README.txt'}")
        return

    try:
        subprocess.run([sys.executable, "-m", "PyInstaller", "--version"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise SystemExit(
            "PyInstaller is not installed in this environment. "
            "Install it with: uv pip install pyinstaller"
        ) from exc

    if not UI_DIR.exists():
        raise SystemExit(f"Missing UI directory: {UI_DIR}")

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    print("Running PyInstaller...")
    subprocess.run(cmd, check=True)

    vp_dir = bundle_dir / "voicepacks"
    vp_dir.mkdir(parents=True, exist_ok=True)
    readme_path = bundle_dir / "README.txt"
    readme_path.write_text(README_TEXT, encoding="utf-8")

    # Remove any accidental stray files if staging left anything behind
    print(f"Portable build ready: {bundle_dir}")
    print(f"Empty voicepacks dir: {vp_dir}")
    print(f"Startup guide:        {readme_path}")


if __name__ == "__main__":
    main()
