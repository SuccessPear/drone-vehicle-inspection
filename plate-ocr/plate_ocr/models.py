"""Local OCR adapters. All receive the same OpenCV BGR plate crop."""
import cv2
import numpy as np
import onnxruntime as ort

from .prepare import ROOT, download, normalized


def fast_plate(checkpoint):
    from fast_plate_ocr import LicensePlateRecognizer
    from fast_plate_ocr.inference.hub import AVAILABLE_ONNX_MODELS

    weights_url, config_url = AVAILABLE_ONNX_MODELS[checkpoint]
    directory = ROOT / "models" / checkpoint
    weights = download(weights_url, directory / "model.onnx")
    config = download(config_url, directory / "plate.yaml")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    recognizer = LicensePlateRecognizer(
        onnx_model_path=weights, plate_config_path=config, device="cpu", sess_options=options
    )
    gray = recognizer.config.image_color_mode == "grayscale"

    def predict(image):
        colorspace = cv2.COLOR_BGR2GRAY if gray else cv2.COLOR_BGR2RGB
        result = recognizer.run_one(cv2.cvtColor(image, colorspace), return_confidence=True)
        confidence = None if result.char_probs is None else float(np.mean(result.char_probs))
        return result.plate, confidence

    return predict


def plate_text_from_lines(result):
    """Keep the tallest text and similarly sized rows or segments in reading order."""
    if not len(result) or result.boxes is None:
        return "", None
    lines = []
    for text, score, points in zip(result.txts, result.scores, result.boxes, strict=True):
        if not normalized(text):
            continue
        # The vertical edge lengths are robust to text-line rotation.
        height = (np.linalg.norm(points[3] - points[0]) +
                  np.linalg.norm(points[2] - points[1])) / 2
        center_x, center_y = points.mean(axis=0)
        lines.append((center_y, center_x, float(height), text, float(score)))
    if not lines:
        return "", None
    tallest = max(line[2] for line in lines)
    selected = sorted(line for line in lines if line[2] >= tallest * .65)
    rows = []
    for line in selected:
        if not rows or line[0] - rows[-1][0][0] > tallest * .55:
            rows.append([])
        rows[-1].append(line)
    ordered = [line for row in rows for line in sorted(row, key=lambda item: item[1])]
    return " ".join(line[3] for line in ordered), float(np.mean([line[4] for line in ordered]))


def ppocr():
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    recognizer = RapidOCR(params={
        "Global.model_root_dir": str(ROOT / "models" / "rapidocr"),
        "Global.use_cls": False,
        "Global.text_score": .3,
        "Global.min_side_len": 96,
        "Global.log_level": "warning",
        "Det.ocr_version": OCRVersion.PPOCRV5,
        "Det.model_type": ModelType.MOBILE,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE,
        "Rec.lang_type": LangRec.LATIN,
        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    })

    def predict(image):
        result = recognizer(image, use_det=True)
        text, confidence = plate_text_from_lines(result)
        if text:
            return text, confidence
        # Try the supplied crop as one line when no text regions survive.
        fallback = recognizer(image, use_det=False)
        if not fallback.txts:
            return "", None
        return fallback.txts[0], float(fallback.scores[0])

    return predict


MODELS = {
    "CCT-S v2 Global": lambda: fast_plate("cct-s-v2-global-model"),
    "MobileViT v2 Global": lambda: fast_plate("global-plates-mobile-vit-v2-model"),
    "PP-OCRv5 Mobile": ppocr,
}
