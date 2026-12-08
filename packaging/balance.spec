# -*- mode: python ; coding: utf-8 -*-
# PyInstaller 설정:  pyinstaller packaging/balance.spec
# 결과물은 파이썬 없이 실행되는 단일 실행 파일 하나다. web/ 과 models/ 가 안에 들어간다.
import os
import sys

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
datas = [(os.path.join(ROOT, "balance", "web"), "web")]
models = os.path.join(ROOT, "models")
if os.path.isdir(models):
    datas += [(os.path.join(models, f), "models") for f in os.listdir(models) if f.endswith((".onnx", ".txt"))]

a = Analysis(
    [os.path.join(ROOT, "packaging", "entry.py")],
    pathex=[ROOT],
    datas=datas,
    hiddenimports=[],
    excludes=["tkinter", "matplotlib", "scipy", "pandas", "PIL", "IPython", "pytest", "colour", "skimage"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name="ShotBalance",
    console=False,
    icon=os.path.join(ROOT, "packaging", "balance.ico") if sys.platform == "win32" else None,
    upx=False,
)
if sys.platform == "darwin":
    # macOS: 더블클릭으로 여는 .app 번들. 서명하지 않은 앱이라 처음 한 번은 우클릭 → 열기로 실행한다
    app = BUNDLE(
        exe,
        name="ShotBalance.app",
        icon=None,
        bundle_identifier="com.kammy0328.shotbalance",
        info_plist={"CFBundleShortVersionString": "0.8.2", "NSHighResolutionCapable": True,
                    "LSMinimumSystemVersion": "12.0"},
    )
