"""FER-2013 üzerinde MobileNetV2 duygu modeli.

Gerçek ağırlıklar `models/` altına, `--smoke` çıktıları `models/smoke/` altına yazılır.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.emotion_model import EMOTIONS

ROOT = Path(__file__).resolve().parent


def _keras():
    import tensorflow as tf

    return tf, tf.keras


def build_inference(img: int, weights):
    _tf, keras = _keras()
    inputs = keras.Input(shape=(img, img, 3), name="face")
    scaled = keras.layers.Rescaling(1 / 127.5, offset=-1.0, name="preprocess")(inputs)
    base = keras.applications.MobileNetV2(
        include_top=False,
        weights=weights,
        input_shape=(img, img, 3),
    )
    base.trainable = False
    features = base(scaled, training=False)
    pooled = keras.layers.GlobalAveragePooling2D(name="gap")(features)
    dropped = keras.layers.Dropout(0.3)(pooled)
    outputs = keras.layers.Dense(len(EMOTIONS), activation="softmax", name="emotion")(dropped)
    model = keras.Model(inputs, outputs, name="emotion_model")
    return model, base


def _augment():
    _tf, keras = _keras()
    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(10 / 360),
            keras.layers.RandomZoom(0.1),
            keras.layers.RandomBrightness(0.2),
        ],
        name="augmentation",
    )


def training_model(infer):
    _tf, keras = _keras()
    inputs = keras.Input(shape=infer.input_shape[1:])
    return keras.Model(inputs, infer(_augment()(inputs)), name="emotion_train")


def unfreeze_tail(base, n: int = 30) -> None:
    _tf, keras = _keras()
    base.trainable = True
    frozen = base.layers[:-n] if len(base.layers) > n else []
    for layer in frozen:
        layer.trainable = False
    for layer in base.layers[-n:]:
        layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)


def _class_weight(labels: np.ndarray) -> dict[int, float]:
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.arange(len(EMOTIONS))
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return {int(i): float(w) for i, w in zip(classes, weights)}


def _smoke_batch(n: int, img: int):
    import tensorflow as tf

    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, size=(n, 48, 48), dtype=np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    resized = tf.image.resize(rgb, (img, img)).numpy().astype(np.float32)
    labels = np.arange(n) % len(EMOTIONS)
    return resized, labels


def _directory_data(root: Path, img: int, smoke: bool):
    if smoke:
        images, labels = _smoke_batch(50, img)
        return (images, labels), (images[:10], labels[:10]), {name: int((labels == i).sum()) for i, name in enumerate(EMOTIONS)}
    _tf, keras = _keras()
    train_dir = root / "train"
    test_dir = root / "test"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Eğitim klasörü yok: {train_dir}")
    train = keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        class_names=EMOTIONS,
        image_size=(img, img),
        color_mode="rgb",
        batch_size=32,
        shuffle=True,
    )
    test = None
    if test_dir.is_dir():
        test = keras.utils.image_dataset_from_directory(
            test_dir,
            labels="inferred",
            label_mode="int",
            class_names=EMOTIONS,
            image_size=(img, img),
            color_mode="rgb",
            batch_size=32,
            shuffle=False,
        )
    counts = {name: 0 for name in EMOTIONS}
    labels = []
    for idx, name in enumerate(EMOTIONS):
        folder = train_dir / name
        n_files = len([p for p in folder.glob("*") if p.is_file()]) if folder.is_dir() else 0
        counts[name] = n_files
        labels.extend([idx] * n_files)
    return train, test if test is not None else train, counts | {"_labels": np.asarray(labels, dtype=int)}


def _predict_labels(model, data):
    if isinstance(data, tuple):
        probs = model.predict(data[0], verbose=0)
        return data[1], np.argmax(probs, axis=1)
    y_true = []
    y_pred = []
    for batch, labels in data:
        probs = model.predict(batch, verbose=0)
        y_true.append(labels.numpy())
        y_pred.append(np.argmax(probs, axis=1))
    return np.concatenate(y_true), np.concatenate(y_pred)


def _save_plots(out: Path, y_true, y_pred, counts: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(EMOTIONS))))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=EMOTIONS).plot(ax=ax, colorbar=False, xticks_rotation=45)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    names = list(EMOTIONS)
    ax.bar(names, [counts.get(name, 0) for name in names], color="#2F5BEA")
    ax.set_ylabel("Örnek")
    fig.tight_layout()
    fig.savefig(out / "class_distribution.png")
    plt.close(fig)


def train(data: str, epochs: int, img: int, smoke: bool) -> Path:
    _tf, keras = _keras()
    out = ROOT / "models" / ("smoke" if smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    weights = None if smoke else "imagenet"
    infer, base = build_inference(img, weights)
    trainer = training_model(infer)
    loaded = _directory_data(Path(data), img, smoke)
    train_data, test_data, counts = loaded
    labels = train_data[1] if smoke else counts.pop("_labels")
    class_weight = _class_weight(np.asarray(labels))
    phase1 = 1 if smoke else min(5, epochs)
    trainer.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    if smoke:
        trainer.fit(
            train_data[0],
            train_data[1],
            epochs=phase1,
            batch_size=10,
            class_weight=class_weight,
            verbose=2,
        )
    else:
        trainer.fit(train_data, epochs=phase1, class_weight=class_weight, verbose=2)
    if not smoke and epochs > phase1:
        unfreeze_tail(base, 30)
        trainer.compile(
            optimizer=keras.optimizers.Adam(1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        trainer.fit(train_data, epochs=epochs - phase1, class_weight=class_weight, verbose=2)
    infer.save(out / "emotion_model.keras")
    y_true, y_pred = _predict_labels(infer, test_data if smoke else test_data)
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    precision, recall, f1, _support = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0, labels=list(range(len(EMOTIONS)))
    )
    distribution = {name: int(counts.get(name, 0)) for name in EMOTIONS}
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "class_distribution": distribution,
        "augmentation": {
            "flip": "horizontal",
            "rotation_deg": 10,
            "zoom": 0.1,
            "brightness": 0.2,
        },
        "epochs": int(phase1 if smoke else epochs),
        "img": int(img),
        "smoke": bool(smoke),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    _save_plots(out, y_true, y_pred, distribution)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="FER duygu modeli eğitimi")
    parser.add_argument("--data", default="fer2013/")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--img", type=int, default=96)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = train(args.data, args.epochs, args.img, args.smoke)
    print(out)


if __name__ == "__main__":
    main()
