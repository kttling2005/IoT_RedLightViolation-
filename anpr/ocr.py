
import re
from pathlib import Path
from paddleocr import PaddleOCR

BASE_DIR = Path(__file__).resolve().parent.parent

_ocr_engine = None


def get_ocr_engine():
    global _ocr_engine

    if _ocr_engine is None:
        _ocr_engine = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False
        )

    return _ocr_engine


def get_image_path(image_path):
    image_path = Path(image_path)

    if not image_path.is_absolute():
        image_path = BASE_DIR / image_path

    return image_path.resolve()


def normalize_text(text):
    return re.sub(
        r"[^A-Z0-9]",
        "",
        text.upper()
    )


def recognize_plate(vehicle_image_path):
    """
    Nhận diện biển số trực tiếp từ ảnh phương tiện.
    Không cần model YOLO phát hiện biển số.
    """

    image_path = get_image_path(vehicle_image_path)

    if not image_path.exists():
        print(f"[OCR] Image not found: {image_path}")

        return {
            "predicted_plate": "UNKNOWN",
            "ocr_confidence": 0
        }

    try:
        engine = get_ocr_engine()

        results = engine.predict(str(image_path))

        if not results:
            return {
                "predicted_plate": "UNKNOWN",
                "ocr_confidence": 0
            }

        texts = []
        scores = []

        for result in results:
            rec_texts = result.get("rec_texts", [])
            rec_scores = result.get("rec_scores", [])

            for text, score in zip(rec_texts, rec_scores):
                texts.append(normalize_text(text))
                scores.append(float(score))

        # Ghép các vùng chữ để hỗ trợ biển số hai dòng.
        combined_text = "".join(texts)

        # Biển số Việt Nam thường có dạng:
        # 29A12345
        # 29A112345
        plate_pattern = r"\d{2}[A-Z]\d?\d{4,5}"

        candidates = re.findall(
            plate_pattern,
            combined_text
        )

        if not candidates:
            return {
                "predicted_plate": "UNKNOWN",
                "ocr_confidence": 0
            }

        # Chọn ứng viên đầu tiên.
        predicted_plate = candidates[0]

        confidence = (
            sum(scores) / len(scores)
            if scores else 0
        )

        return {
            "predicted_plate": predicted_plate,
            "ocr_confidence": round(confidence, 4)
        }

    except Exception as e:
        print(f"[OCR ERROR] {e}")

        return {
            "predicted_plate": "UNKNOWN",
            "ocr_confidence": 0
        }
