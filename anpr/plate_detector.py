from pathlib import Path
import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "license_plate.pt"

PLATE_DIR = (
    BASE_DIR / "anpr" / "evidence" / "plates"
)

PLATE_DIR.mkdir(parents=True, exist_ok=True)

_model = None

def get_model():
    global _model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Chưa có model phát hiện biển số: {MODEL_PATH}"
        )

    if _model is None:
        _model = YOLO(str(MODEL_PATH))

    return _model


def detect_plate(image_path, violation_id):
    image_path = Path(image_path)

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")

    model = get_model()

    results = model.predict(
        source=image,
        conf=0.25,
        verbose=False
    )

    if not results or results[0].boxes is None:
        return None

    boxes = results[0].boxes

    if len(boxes) == 0:
        return None

    confidences = boxes.conf.cpu().numpy()
    best_index = int(confidences.argmax())

    confidence = float(confidences[best_index])

    x1, y1, x2, y2 = (
        boxes.xyxy[best_index]
        .cpu()
        .numpy()
        .astype(int)
    )

    height, width = image.shape[:2]

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)

    plate_image = image[y1:y2, x1:x2]

    if plate_image.size == 0:
        return None

    output_path = PLATE_DIR / f"violation_{violation_id}_plate.jpg"

    saved = cv2.imwrite(str(output_path), plate_image)

    if not saved:
        raise IOError("Không lưu được ảnh biển số.")

    return {
        "plate_path": output_path.relative_to(BASE_DIR).as_posix(),
        "confidence": confidence
    }