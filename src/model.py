"""CNN architecture for Mel-spectrogram audio classification."""
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_model(input_shape, num_classes):
    inputs = keras.Input(shape=input_shape)
    x = layers.Permute((2, 1, 3))(inputs)
    x = layers.Reshape((input_shape[1], input_shape[0]))(x)
    x = layers.Conv1D(
        64, 7, padding="same", activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Conv1D(
        128, 5, padding="same", activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv1D(
        128, 3, padding="same", activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
    )(x)
    x = layers.Concatenate()([
        layers.GlobalAveragePooling1D()(x),
        layers.GlobalMaxPooling1D()(x),
    ])
    x = layers.Dense(
        64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)
    )(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
