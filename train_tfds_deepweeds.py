import argparse
import json
import os

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds


IMG_SIZE = 224


def preprocess(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def main():
    parser = argparse.ArgumentParser(description="Train a DeepWeeds classifier using TFDS")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="./tfds_data")
    parser.add_argument("--output-dir", type=str, default="./models")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load TFDS dataset. DeepWeeds is ~256x256 RGB images with integer labels.
    builder = tfds.builder("deep_weeds", data_dir=args.data_dir)
    info = builder.info
    num_examples = info.splits["train"].num_examples
    num_classes = info.features["label"].num_classes
    class_names = list(info.features["label"].names)

    ds = tfds.load("deep_weeds", split="train", as_supervised=True, data_dir=args.data_dir)
    ds = ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)

    # Shuffle then split into train/val.
    ds = ds.shuffle(buffer_size=min(num_examples, 20000), seed=args.seed, reshuffle_each_iteration=True)
    val_size = int(num_examples * args.val_ratio)
    train_size = num_examples - val_size

    train_ds = ds.take(train_size).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = ds.skip(train_size).take(val_size).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    # Transfer learning: MobileNetV2 backbone.
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    ckpt_path = os.path.join(args.output_dir, "deepweeds_mobilenetv2.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            ckpt_path, monitor="val_accuracy", mode="max", save_best_only=True, verbose=1
        )
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # Save class names for the prediction script.
    with open(os.path.join(args.output_dir, "classes.json"), "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    # Save a final copy too (in case the checkpoint never improves).
    model.save(ckpt_path)
    print("[INFO] Training complete.")
    print(f"[INFO] Model saved to: {ckpt_path}")


if __name__ == "__main__":
    # Helps make results repeatable-ish across runs.
    tf.random.set_seed(42)
    np.random.seed(42)
    main()

