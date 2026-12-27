# Model architectures
from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers, regularizers

from .config import TrainConfig

METRICS_NAMES = ["accuracy", "precision", "recall", "auc"]


def _metrics():
    return [
        keras.metrics.BinaryAccuracy(name="accuracy"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
        keras.metrics.AUC(name="auc"),
        keras.metrics.AUC(name="pr_auc", curve="PR"),
    ]


def _conv_block(x, filters: int, l2: float, name: str):
    reg = regularizers.l2(l2)
    for i in (1, 2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                          kernel_regularizer=reg, name=f"{name}_conv{i}")(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i}")(x)
    return x


def _head(feature_shape, dropout: float, hidden: int | None, l2: float) -> keras.Model:
    fin = keras.Input(shape=feature_shape, name="feature_map")
    x = layers.GlobalAveragePooling2D(name="gap")(fin)
    x = layers.Dropout(dropout, name="drop1")(x)
    if hidden:
        x = layers.Dense(hidden, activation="relu", kernel_regularizer=regularizers.l2(l2), name="fc")(x)
        x = layers.Dropout(dropout / 2, name="drop2")(x)
    out = layers.Dense(1, activation="sigmoid", dtype="float32", name="prob_parasitized")(x)
    return keras.Model(fin, out, name="head")


def build_custom_cnn(cfg: TrainConfig) -> keras.Model:
    s, f = cfg.img_size, cfg.base_filters
    inp = keras.Input(shape=(s, s, 3), name="image")
    x = layers.Rescaling(1.0 / 255, name="rescale")(inp)
    for i, mult in enumerate((1, 2, 4)):
        x = _conv_block(x, f * mult, cfg.l2, name=f"block{i + 1}")
        x = layers.MaxPooling2D(name=f"block{i + 1}_pool")(x)
        x = layers.SpatialDropout2D(0.1, name=f"block{i + 1}_sdrop")(x)
    x = _conv_block(x, f * 8, cfg.l2, name="block4")
    x = layers.MaxPooling2D(name="block4_pool")(x)   # 128 -> 8x8 feature map
    features = keras.Model(inp, x, name="features")

    head = _head(features.output.shape[1:], cfg.dropout, hidden=128, l2=cfg.l2)
    out = head(features(inp))
    return keras.Model(inp, out, name="custom_cnn")


def build_model(cfg: TrainConfig) -> keras.Model:
    builders = {"custom_cnn": build_custom_cnn}
    if cfg.model not in builders:
        raise ValueError(f"unknown model {cfg.model!r}; choose from {list(builders)}")
    return builders[cfg.model](cfg)


def compile_model(model: keras.Model, lr: float) -> keras.Model:
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.BinaryCrossentropy(),
                  metrics=_metrics())
    return model


def count_params(model: keras.Model) -> dict:
    import numpy as np

    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    total = int(model.count_params())
    return {"total": total, "trainable": trainable, "non_trainable": total - trainable}
