"""Resolve 가 읽는 LUT 폴더에 ShotBalance 의 LUT 파일을 둔다.

Graph.SetLUT 은 Resolve 의 마스터 LUT 폴더(와 사용자가 추가한 LUT 경로) 아래의 파일만 받는다.
다른 폴더의 절대 경로는 거절한다. 그래서 마스터 폴더 아래에 전용 하위 폴더를 만들고,
SetLUT 에는 그 폴더 기준의 상대 경로("ShotBalance/SB_sat108_den050.cube")를 넘긴다.
새 파일을 만든 뒤에는 Project.RefreshLUTList() 를 불러야 Resolve 가 파일을 찾는다.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from ..color import lut

SUBDIR = "ShotBalance"


def master_dir() -> Path:
    env = os.environ.get("RESOLVE_LUT_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "Blackmagic Design" / "DaVinci Resolve" / "Support" / "LUT"
    if sys.platform == "darwin":
        return Path("/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT")
    for cand in ("/opt/resolve/LUT", "/home/resolve/LUT"):
        if os.path.isdir(cand):
            return Path(cand)
    return Path("/opt/resolve/LUT")


def rel_path(sat: float, density: float) -> str:
    """SetLUT 에 넘기는 경로. 구분자는 Resolve 가 GetLUT 으로 돌려주는 형태(/)에 맞춘다."""
    return f"{SUBDIR}/{lut.lut_name(sat, density)}"


def ensure(root: Path, sat: float, density: float) -> tuple[str, bool]:
    """(상대 경로, 이번에 새로 만들었는지). 폴더에 쓸 수 없으면 OSError."""
    rel = rel_path(sat, density)
    path = root / SUBDIR / lut.lut_name(sat, density)
    if path.is_file() and path.stat().st_size > 1000:
        return rel, False
    path.parent.mkdir(parents=True, exist_ok=True)
    s, d = lut.quantize(sat, density)
    text = lut.cube_text(lut.build(s, d), f"ShotBalance saturation {s:.2f} density {d:.2f} (DaVinci WG/Intermediate)")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="ascii")
    os.replace(tmp, path)
    return rel, True


def ensure_finish(root: Path, knee_i: int, ceil_i: int, created: set | None = None) -> str:
    """마지막 다듬기 LUT (채도 상한 · 하이라이트 롤오프) 를 만들고 SetLUT 에 넘길 상대 경로를 돌려준다. 둘 다 0 이면 빈 문자열.
    이번에 새로 만든 파일은 created 에 적는다 (단계를 찾느라 만들었다가 쓰지 않게 된 것을 지울 수 있게)."""
    from ..color import finlut
    if not knee_i and not ceil_i:
        return ""
    fname = finlut.name(knee_i, ceil_i)
    path = root / SUBDIR / fname
    if not (path.is_file() and path.stat().st_size > 1000):
        if created is not None:
            created.add(fname)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = lut.cube_text(finlut.build(knee_i, ceil_i), f"ShotBalance finish sat-knee {knee_i} highlight {ceil_i}")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="ascii")
        os.replace(tmp, path)
    return f"{SUBDIR}/{fname}"


def drop_unused_finish(root: Path, created: set, keep: set) -> int:
    """이번에 만든 마지막 다듬기 LUT 가운데 어느 컷에도 걸리지 않은 것을 지운다 (한 파일이 3MB 쯤이다).
    전부터 있던 파일은 다른 프로젝트가 쓰고 있을 수 있으므로 건드리지 않는다."""
    n = 0
    for fname in created - keep:
        try:
            (root / SUBDIR / fname).unlink()
            n += 1
        except OSError:
            pass
    return n
