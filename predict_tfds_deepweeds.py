import argparse
import json
import os

import numpy as np
from PIL import Image
import tensorflow as tf


IMG_SIZE = 224


def load_and_preprocess(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)  # (1, H, W, C)
    return arr


def main():
    parser = argparse.ArgumentParser(description="Predict DeepWeeds classes with a trained TFDS model")
    parser.add_argument("--image-path", type=str, required=True)
    parser.add_argument("--model-path", type=str, default="./models/deepweeds_mobilenetv2.keras")
    parser.add_argument("--classes-path", type=str, default="./models/classes.json")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model not found: {args.model_path}")
    if not os.path.exists(args.classes_path):
        raise FileNotFoundError(f"Classes file not found: {args.classes_path}")

    with open(args.classes_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    model = tf.keras.models.load_model(args.model_path)

    x = load_and_preprocess(args.image_path)
    probs = model.predict(x, verbose=0)[0]  # (num_classes,)

    top_k = min(args.top_k, len(probs))
    top_idxs = np.argsort(-probs)[:top_k]

    print("Top predictions:")
    for idx in top_idxs:
        print(f"- {class_names[idx]}: {probs[idx]:.4f}")


if __name__ == "__main__":
    main()

