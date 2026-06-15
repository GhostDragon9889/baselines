"""TensorFlow 2.x compatibility layer for legacy TensorFlow 1.x baselines.

The original baselines codebase was written for TensorFlow 1 graph mode.  Newer
TensorFlow releases still expose most TF1 APIs through ``tensorflow.compat.v1``;
this module centralizes that choice and disables eager/v2 behavior once so the
rest of the legacy algorithms can keep using placeholders, sessions and variable
scopes.
"""

import tensorflow.compat.v1 as tf  # pylint: disable=import-error

# Keep legacy graph/session semantics when running on TensorFlow 2.x.
tf.disable_v2_behavior()

try:  # TensorFlow still ships StagingArea internally even though contrib is gone.
    from tensorflow.python.ops.data_flow_ops import StagingArea  # type: ignore
except Exception:  # pragma: no cover - only used on TF builds that removed it.
    StagingArea = None

__all__ = ["tf", "StagingArea"]
