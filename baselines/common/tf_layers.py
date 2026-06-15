"""Small replacements for the TensorFlow contrib.layers APIs used here."""

from baselines.common.tf_compat import tf


def flatten(inputs):
    return tf.keras.layers.Flatten()(inputs)


def fully_connected(inputs, num_outputs, activation_fn=None, scope=None):
    layer = tf.keras.layers.Dense(num_outputs, activation=activation_fn, name=scope)
    return layer(inputs)


def layer_norm(inputs, center=True, scale=True, scope=None):
    layer = tf.keras.layers.LayerNormalization(center=center, scale=scale, name=scope)
    return layer(inputs)


def l2_regularizer(scale):
    def regularizer(weight):
        return tf.multiply(scale, tf.nn.l2_loss(weight))
    return regularizer


def apply_regularization(regularizer, weights_list=None):
    weights_list = weights_list or tf.trainable_variables()
    if not weights_list:
        return tf.constant(0.0)
    return tf.add_n([regularizer(weight) for weight in weights_list])
