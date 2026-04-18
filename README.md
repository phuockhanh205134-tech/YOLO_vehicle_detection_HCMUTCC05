# YOLO v11 Car Detection Training

This project is set up to train a YOLO v11 model for detecting cars using Ultralytics.

## Setup

1. Place your training images in `data/train/images/`
2. Place corresponding label files (in YOLO format) in `data/train/labels/`
3. Place validation images in `data/val/images/`
4. Place validation labels in `data/val/labels/`

## Data Format

- Images: .jpg, .png, etc.
- Labels: .txt files with YOLO format: class x_center y_center width height (normalized 0-1)

Class 0 is 'car'.

## Training

Run the training script:

```bash
python main.py
```

This will train the model for 100 epochs with image size 640.

## After Training

The trained model will be saved in `runs/train/exp/weights/best.pt`

You can use it for prediction:

```python
from ultralytics import YOLO
model = YOLO('runs/train/exp/weights/best.pt')
results = model.predict('path/to/image.jpg')
```

## Notes

- Ensure your dataset is properly formatted.
- Adjust epochs, imgsz in main.py as needed.
- If you have more classes, update data.yaml accordingly.