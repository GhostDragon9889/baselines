"""Compatibility helpers for modern MuJoCo/Gymnasium environments."""

import contextlib
import warnings


@contextlib.contextmanager
def ignore_mujoco_warnings():
    """Suppress noisy MuJoCo warnings for both mujoco_py and modern mujoco."""
    try:
        import mujoco_py  # type: ignore
    except Exception:
        mujoco_py = None
    if mujoco_py is not None and hasattr(mujoco_py, 'ignore_mujoco_warnings'):
        with mujoco_py.ignore_mujoco_warnings():
            yield
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=UserWarning, module='mujoco')
            warnings.filterwarnings('ignore', category=RuntimeWarning, module='mujoco')
            yield


def has_mujoco():
    try:
        import mujoco  # noqa: F401
        return True
    except Exception:
        try:
            import mujoco_py  # noqa: F401
            return True
        except Exception:
            return False
