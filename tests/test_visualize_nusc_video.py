import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
VISUALIZE_DIR = REPO_ROOT / "projects" / "mmdet3d_plugin" / "visualize"
SCRIPT_PATH = VISUALIZE_DIR / "visualize_nusc_video.py"


def _install_optional_deps(monkeypatch):
    mlab = ModuleType("mayavi.mlab")
    mlab.options = SimpleNamespace(offscreen=False)
    mayavi = ModuleType("mayavi")
    mayavi.mlab = mlab
    monkeypatch.setitem(sys.modules, "mayavi", mayavi)
    monkeypatch.setitem(sys.modules, "mayavi.mlab", mlab)

    try:
        import numpy as real_np
        has_numpy = hasattr(real_np, "array") and hasattr(real_np, "uint8")
    except Exception:
        has_numpy = False

    if not has_numpy:
        class _FakeArray(list):
            def astype(self, _dtype):
                return self

        fake_np = ModuleType("numpy")
        fake_np.uint8 = int
        fake_np.array = lambda data, *args, **kwargs: _FakeArray(data)
        monkeypatch.setitem(sys.modules, "numpy", fake_np)

    try:
        import cv2 as _cv2  # noqa: F401
    except Exception:
        monkeypatch.setitem(sys.modules, "cv2", ModuleType("cv2"))

    try:
        from PIL import Image as _pil_image  # noqa: F401
    except Exception:
        fake_pil = ModuleType("PIL")
        fake_image = ModuleType("PIL.Image")
        fake_pil.Image = fake_image
        monkeypatch.setitem(sys.modules, "PIL", fake_pil)
        monkeypatch.setitem(sys.modules, "PIL.Image", fake_image)

    try:
        from tqdm import tqdm as _tqdm  # noqa: F401
    except Exception:
        fake_tqdm = ModuleType("tqdm")
        fake_tqdm.tqdm = lambda iterable, *args, **kwargs: iterable
        monkeypatch.setitem(sys.modules, "tqdm", fake_tqdm)


def test_visualize_nusc_video_imports_draw_nusc_occupancy(monkeypatch):
    """visualize_nusc_video.py imports draw_nusc_occupancy from visualize_nusc."""
    _install_optional_deps(monkeypatch)
    monkeypatch.syspath_prepend(str(VISUALIZE_DIR))
    monkeypatch.setitem(sys.modules, "visualize_nusc", None)
    monkeypatch.delitem(sys.modules, "visualize_nusc")

    ns = runpy.run_path(str(SCRIPT_PATH), run_name="not_main")

    import visualize_nusc

    assert ns["draw_nusc_occupancy"] is visualize_nusc.draw_nusc_occupancy


def test_visualize_nusc_video_imports_when_only_numpy_installed(monkeypatch):
    """visualize_nusc_video.py imports when numpy exists without cv2/PIL/tqdm."""
    class _FakeArray(list):
        def astype(self, _dtype):
            return self

    fake_np = ModuleType("numpy")
    fake_np.uint8 = int
    fake_np.array = lambda data, *args, **kwargs: _FakeArray(data)
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    for mod_name in ("cv2", "PIL", "PIL.Image", "tqdm", "mayavi", "mayavi.mlab"):
        monkeypatch.setitem(sys.modules, mod_name, None)

    _install_optional_deps(monkeypatch)
    monkeypatch.syspath_prepend(str(VISUALIZE_DIR))
    monkeypatch.setitem(sys.modules, "visualize_nusc", None)
    monkeypatch.delitem(sys.modules, "visualize_nusc")

    ns = runpy.run_path(str(SCRIPT_PATH), run_name="not_main")

    import visualize_nusc

    assert ns["draw_nusc_occupancy"] is visualize_nusc.draw_nusc_occupancy
