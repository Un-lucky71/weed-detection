# Weed detection (sample): DeepWeeds image classifier (TFDS)

This is a **basic, end-to-end sample** that trains an image classifier on a public weed dataset using **TensorFlow Datasets**.

## Dataset
It uses TensorFlow Datasets: `deep_weeds` (8 weed species + 1 `Negative` class).

## What it creates
- A trained model: `models/deepweeds_mobilenetv2.keras`
- Class names: `models/classes.json`

## 1) Install requirements
From this folder:
```bash
pip install -r requirements.txt
```

## 2) Train
```bash
python train_tfds_deepweeds.py --epochs 3 --batch-size 32
```

Optional:
```bash
python train_tfds_deepweeds.py --epochs 3 --batch-size 32 --val-ratio 0.1 --data-dir ./tfds_data
```

## 3) Predict
```bash
python predict_tfds_deepweeds.py --image-path path/to/your_image.jpg
```

The script prints the top-3 predicted classes.

## Expected runtime
First run downloads ~470MB for TFDS `deep_weeds`, then training runs on CPU/GPU depending on your setup.

