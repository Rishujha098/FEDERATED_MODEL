import tensorflow as tf
from tensorflow.keras.layers import (
    Input, DepthwiseConv1D, Conv1D,
    BatchNormalization, ReLU,
    MaxPooling1D, GRU,
    Dense, Dropout
)
from tensorflow.keras.models import Model


def build_mobilenet_gru(input_shape, num_classes):
    inputs = Input(shape=input_shape)

    x = DepthwiseConv1D(kernel_size=3, padding="same")(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)

    x = Conv1D(64, kernel_size=1, padding="same")(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)

    x = MaxPooling1D(pool_size=2)(x)

    x = GRU(64)(x)

    x = Dense(32, activation="relu")(x)
    x = Dropout(0.3)(x)

    outputs = Dense(num_classes, activation="softmax")(x)

    return Model(inputs, outputs)