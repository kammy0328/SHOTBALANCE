"""실행 진입점:  python -m balance  [--demo] [--port N] [--no-window]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from . import APP_NAME, __version__, config


def _running_instance(lock: Path) -> str | None:
    """이미 떠 있는 인스턴스가 있으면 그 주소를 돌려준다."""
    try:
        port = json.loads(lock.read_text(encoding="utf-8"))["port"]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=0.7) as r:
            if json.loads(r.read()).get("app") == APP_NAME:
                return f"http://127.0.0.1:{port}/"
    except Exception:  # noqa: BLE001
        return None
    return None


def _setup_log() -> None:
    """콘솔이 없는 실행(pythonw, exe, Mac 의 .app)에서는 출력이 갈 곳이 없으므로 로그 파일로 돌린다.
    프로그램이 갑자기 꺼질 때 원인을 남긴다: 잡히지 않은 오류(스레드 포함)와 파이썬 밖에서 죽은 것(faulthandler)."""
    import faulthandler
    import threading
    import traceback
    try:
        path = config.data_dir() / "balance.log"
        if path.is_file() and path.stat().st_size > 1_000_000:
            path.replace(path.with_suffix(".old.log"))
        f = open(path, "a", encoding="utf-8", buffering=1)
    except OSError:
        return
    frozen = bool(getattr(sys, "frozen", False))
    if frozen or sys.stdout is None:
        sys.stdout = f
    if frozen or sys.stderr is None:
        sys.stderr = f
    print(f"\n==== {APP_NAME} {__version__} 시작 {time.strftime('%Y-%m-%d %H:%M:%S')} ({sys.platform}) ====", file=f, flush=True)
    try:
        faulthandler.enable(f, all_threads=True)          # 메모리 오류 등으로 죽을 때 스택을 남긴다
    except (OSError, ValueError, RuntimeError):
        pass

    def hook(a):
        print(f"[스레드 {a.thread.name if a.thread else '?'}] 잡히지 않은 오류", file=f, flush=True)
        traceback.print_exception(a.exc_type, a.exc_value, a.exc_traceback, file=f)
    threading.excepthook = hook


def _fatal(text: str, icon: int = 0x10) -> None:
    """메시지 창. icon: 0x10 오류, 0x40 안내."""
    print(text, file=sys.stderr, flush=True)
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text[:1500], APP_NAME, icon)
        except Exception:  # noqa: BLE001
            pass
    elif sys.platform == "darwin":
        try:
            import subprocess
            msg = text[:900].replace("\\", "/").replace('"', "'")
            subprocess.run(["osascript", "-e", f'display dialog "{msg}" with title "{APP_NAME}" buttons {{"확인"}} default button 1'],
                           check=False, timeout=600)
        except Exception:  # noqa: BLE001
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=APP_NAME.lower(), description=f"{APP_NAME} {__version__} — Resolve 샷 밸런싱")
    ap.add_argument("--demo", action="store_true", help="Resolve 없이 합성 타임라인으로 실행")
    ap.add_argument("--port", type=int, default=0, help="서버 포트 (기본: 자동)")
    ap.add_argument("--no-window", action="store_true", help="창을 띄우지 않고 서버만 실행")
    ap.add_argument("--data", type=str, default=None, help="설정 · 캐시를 둘 폴더")
    ap.add_argument("--fieldtest", nargs="+", metavar="FILE",
                    help="현장 테스트: <색보정 전 영상> <편집 XML> [색보정 마스터]. Resolve 없이 분석만 돌린다")
    ap.add_argument("--out", type=str, default=None, help="현장 테스트 결과를 둘 폴더")
    ap.add_argument("--space", type=str, default="logc4_awg4", help="현장 테스트에서 쓸 입력 색공간 id")
    ap.add_argument("--hq", action="store_true", help="현장 테스트에서 고정밀 인물 인식 모델을 받아 쓴다 (비상업 라이선스)")
    args = ap.parse_args(argv)
    if args.data:
        os.environ["BALANCE_DATA_DIR"] = args.data
    _setup_log()

    if args.fieldtest:
        import traceback
        try:
            from . import fieldtest
            if len(args.fieldtest) < 2:
                raise SystemExit("--fieldtest 에는 영상과 XML 이 필요합니다")
            baked, xml = args.fieldtest[0], args.fieldtest[1]
            master = args.fieldtest[2] if len(args.fieldtest) > 2 else None
            out = args.out or str(Path(xml).parent / "ShotBalance_fieldtest")
            z = fieldtest.run(baked, xml, master, out, spaces=(args.space,), hq=args.hq)
            _fatal(f"현장 테스트가 끝났습니다. 오류가 아니라 완료 안내입니다.\n\n{z}", 0x40)
            return 0
        except Exception:  # noqa: BLE001
            _fatal("현장 테스트가 실패했습니다.\n\n" + traceback.format_exc())
            return 1

    try:
        from .core import Engine
        from .server import AppServer
        from .window import open_window

        lock = config.data_dir() / "instance.json"
        if not args.demo and not args.port:
            url = _running_instance(lock)
            if url:
                open_window(url, config.data_dir() / "webview")
                return 0
        server = AppServer(lambda notify: Engine(notify), port=args.port)
    except Exception:  # noqa: BLE001
        import traceback
        _fatal("ShotBalance 를 시작하지 못했습니다.\n\n" + traceback.format_exc())
        return 1

    server.start()
    try:
        lock.write_text(json.dumps({"port": server.port, "pid": os.getpid()}), encoding="utf-8")
    except OSError:
        pass
    server.engine.connect(demo=args.demo)
    url = server.url + ("?demo=1" if args.demo else "")
    print(f"{APP_NAME} {__version__}  {url}", flush=True)
    proc = None
    if not args.no_window:
        proc = open_window(url, config.data_dir() / "webview")
    try:
        server.wait(idle_exit=None if args.no_window else 8.0, proc=proc)
    finally:
        server.stop()
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            lock.unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
