"""Build a portable Windows onedir bundle for Huozi TTS using PyInstaller."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENTRY_SCRIPT = PROJECT_ROOT / "scripts" / "portable_entry.py"
UI_DIR = PROJECT_ROOT / "src" / "huozi" / "ui"
DEFAULT_DIST_DIR = PROJECT_ROOT / "dist" / "portable"
DEFAULT_BUILD_DIR = PROJECT_ROOT / "build" / "portable"
APP_NAME = "AutoSpliceTTS"

REQUIRED_MODULES = [
    ("numpy", "numpy"),
    ("soundfile", "soundfile"),
    ("pypinyin", "pypinyin"),
    ("webview", "pywebview"),
    ("PyInstaller", "pyinstaller"),
]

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

README_TEXT = """auto-splice-tts（自动切片活字印刷 TTS 便携版）
==============================================

项目仓库：https://github.com/AoyamaKiu/auto-splice-tts
开源协议：MIT + No Capture License (MITNC-1.1)

示例语音包获取（外部网盘）：
https://drive.google.com/drive/folders/1c0ca-MoTuG5wNaFLGGsIJbVykwR9ikhm?usp=sharing
（外部语音包仅供粉丝同好非商用学习与娱乐交流，不随程序分发；若涉版权请通过 GitHub Issue 联系移除。）

启动方式：
1. 从上方网盘下载语音包压缩包（如 zimin_v1.huozi.zip），放入本目录的 voicepacks/ 或启动后直接拖入窗口导入。
2. 双击 AutoSpliceTTS.exe 即可启动桌面应用。
3. 命令行参数（可选）：
   - 无窗口仅启动本地 API：AutoSpliceTTS.exe --headless --port 8765
   - 使用系统浏览器打开：AutoSpliceTTS.exe --browser
   - 指定语音包目录：AutoSpliceTTS.exe --voicepacks-dir D:\\path\\to\\voicepacks
   - 本地接口文档：http://127.0.0.1:8765/api/openapi.json
"""


def check_required_modules() -> None:
    missing: list[str] = []
    for mod_name, pkg_name in REQUIRED_MODULES:
        try:
            importlib.import_module(mod_name)
        except Exception:
            missing.append(pkg_name)
    if missing:
        raise SystemExit(
            f"Missing required build/runtime packages in {sys.executable}: {', '.join(missing)}\n"
            f"Install with: uv pip install --python \"{sys.executable}\" {' '.join(missing)}"
        )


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
        "--add-data",
        f"{PROJECT_ROOT / 'data' / 'zh_syllables.json'}{sep}data",
        "--collect-all",
        "pypinyin",
        "--collect-all",
        "soundfile",
        "--collect-all",
        "webview",
        "--collect-all",
        "pythonnet",
        "--collect-all",
        "clr_loader",
        "--hidden-import",
        "pypinyin",
        "--hidden-import",
        "clr",
        "--hidden-import",
        "pythonnet",
        "--hidden-import",
        "clr_loader",
        "--hidden-import",
        "src.huozi.desktop_app",
    ]
    if not console:
        cmd.append("--noconsole")
    for mod in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ENTRY_SCRIPT))
    return cmd


DOTNET_CONFIG_XML = """<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <runtime>
    <loadFromRemoteSources enabled="true" />
  </runtime>
</configuration>
"""


def _reset_bundle_integrity(bundle_dir: Path) -> None:
    """Strip inherited Low Mandatory Level ACL on Windows (best-effort)."""
    if not sys.platform.startswith("win"):
        return
    try:
        proc = subprocess.run(
            ["icacls", str(bundle_dir), "/setintegritylevel", "(OI)(CI)M", "/T", "/Q"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            print(f"Integrity level reset to Medium: {bundle_dir}")
        else:
            print(
                f"Note: could not raise integrity level automatically (rc={proc.returncode}). "
                f"If the parent directory has Low Mandatory Level, run in a normal PowerShell:\n"
                f'  icacls "{bundle_dir}" /setintegritylevel "(OI)(CI)M" /T\n'
                f"Or build outside the low-integrity folder with --dist-dir.",
                file=sys.stderr,
            )
    except Exception as exc:
        print(f"Note: skipped icacls integrity reset ({exc})", file=sys.stderr)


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
        print("Post-build actions:")
        print(f"  1. Create empty directory: {bundle_dir / 'voicepacks'}")
        print(f"  2. Write startup guide:    {bundle_dir / 'README.txt'}")
        print(f"  3. Write .NET config:      {bundle_dir / f'{APP_NAME}.exe.config'}")
        print(f"  4. Reset integrity level:  icacls \"{bundle_dir}\" /setintegritylevel \"(OI)(CI)M\" /T /Q")
        return

    check_required_modules()
    if not ENTRY_SCRIPT.exists():
        raise SystemExit(f"Missing entry script: {ENTRY_SCRIPT}")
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
    config_path = bundle_dir / f"{APP_NAME}.exe.config"
    config_path.write_text(DOTNET_CONFIG_XML, encoding="utf-8")
    _reset_bundle_integrity(bundle_dir)

    print(f"Portable build ready: {bundle_dir}")
    print(f"Empty voicepacks dir: {vp_dir}")
    print(f"Startup guide:        {readme_path}")
    print(f".NET remote config:   {config_path}")


if __name__ == "__main__":
    main()
