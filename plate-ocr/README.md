# Plate OCR for drone inspection

This project compares three local OCR checkpoints on pre-localized vehicle plates. It measures text recognition after a plate crop has been supplied. The completed results are in [results/benchmark/REPORT.md](results/benchmark/REPORT.md).

| Source | Input |
|---|---|
| OpenALPR US | 128 unique plate crops sampled from the public OCR benchmark |
| Vietnamese License Plate OCR | 110 unique plates from the car-prefixed validation samples |
| MIMOS paper Figure 6 | Eight actual drone-view crops with predictions for visual inspection. Reference transcripts are unavailable for these crops. |

Each labeled plate is evaluated in its native crop and two deterministic simulated conditions. Moderate uses a width cap of 72 pixels, while severe uses 40 pixels. Both introduce perspective distortion, blur, and JPEG compression. Each condition uses the same plate identities. These results measure sensitivity to simulated degradation. Real flight accuracy requires transcribed drone footage. EPFL lists a Mini-drone dataset with reference plate text, but its public FTP connection timed out in this environment.

The benchmark uses CCT-S v2 Global and MobileViT v2 Global from FastPlateOCR, plus PP-OCRv5 Mobile Latin via RapidOCR. All inference runs locally on CPU with two inference threads. Reports record exact match, character error rate, blank output rate, median latency, and p95 latency. The tested checkpoints have incomplete published training-image provenance, so exact overlap with public native crops is unknown.

## Run

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python -m plate_ocr.prepare --limit 128 --seed 42
    .venv/bin/python -m plate_ocr.run --output results/repeat

The first preparation downloads the source archives and checks their SHA-256 digests. Model files are downloaded and cached locally on the first benchmark. Use a fresh output directory each time. The existing data/manifest.json records the exact images, labels, and image hashes used in the completed run.

Each run saves:

- REPORT.md with the metric table, conditions, source links, and annotated image links.
- predictions.csv with text and latency for every crop and model.
- metrics.csv and summary.json with aggregate scores and checkpoint hashes.
- PNG comparison sheets showing the crop, its native dimensions, reference text if available, and each model's output.

## Evaluate your own drone crops

Create a JSON manifest with one dataset object containing name, source, sampling, and a records array. Each record uses id, image (absolute or relative to this project), condition, reference, width, height, and sha256. Use a unique ID per plate observation. Set reference to the human-verified plate text or to JSON null if it cannot be verified. Then run:

    .venv/bin/python -m plate_ocr.run --manifest data/my-drone-crops.json --output results/my-drone

The model scores assume that the crop covers the intended plate. For a flight evaluation, also track plate detection misses and cases where the camera cannot provide a readable plate. Keep different recording flights or lots separate when selecting settings.

Original sources: [OpenALPR benchmarks](https://github.com/openalpr/benchmarks), [Vietnamese License Plate OCR](https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr), [MIMOS publication](https://ojs.bonviewpress.com/index.php/AIA/article/download/421/235/18903), and [EPFL Mini-drone dataset](https://www.epfl.ch/labs/mmspg/downloads/mini-drone/).
