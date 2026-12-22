"""Top-level entry script for PyInstaller frozen builds."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _unblock_zone_identifiers() -> None:
    """Best-effort removal of Windows Mark-of-the-Web (:Zone.Identifier) streams."""
    if not sys.platform.startswith("win"):
        return
    roots: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            roots.append(Path(meipass))
        roots.append(Path(sys.executable).resolve().parent)
    seen: set[Path] = set()
    target_subdirs = ("pythonnet", "clr_loader", "webview")
    target_exts = {".dll", ".pyd", ".exe"}

    for root in roots:
        if not root.exists():
            continue
        candidates: list[Path] = []
        try:
            for item in root.iterdir():
                if item.is_file() and item.suffix.lower() in target_exts:
                    candidates.append(item)
        except OSError:
            pass
        for sub in target_subdirs:
            sub_dir = root / sub
            if not sub_dir.is_dir():
                continue
            try:
                for p in sub_dir.rglob("*"):
                    if p.is_file() and p.suffix.lower() in target_exts:
                        candidates.append(p)
            except OSError:
                pass
        for fpath in candidates:
            if fpath in seen:
                continue
            seen.add(fpath)
            ads = f"{fpath}:Zone.Identifier"
            try:
                if os.path.exists(ads):
                    os.remove(ads)
            except OSError:
                pass


if __name__ == "__main__":
    _unblock_zone_identifiers()
    from src.huozi.desktop_app import main

    main()
