# Vehicle inspection

The default command estimates the **complete 3D bounding box** of each detected vehicle from a calibrated RGB image or video. It uses a published YOLOX MonoFlex ONNX checkpoint, which predicts position, size and yaw from the whole frame. The output shows an orange front face and blue rear face. It records metric camera coordinates and the projected corners in JSON.

    .venv/bin/python -m inspection data/kitti-demo-first.png --calibration data/kitti-demo-calibration.txt --output results/my-3d-image
    .venv/bin/python -m inspection data/kitti-demo.mp4 --calibration data/kitti-demo-calibration.txt --output results/my-3d-video

The input requires the camera calibration for the exact image resolution. Use KITTI P2 text for the sample, or supply your own JSON with width, height and a 3x3 camera_matrix. Optional distortion_coefficients use the OpenCV pinhole format. If distortion coefficients are supplied, image coordinates refer to the undistorted frame saved with the overlay. Keep the same calibration through a video, including focal length and zoom. The ONNX weights download to the local models folder on first use.

- An image run saves annotated.jpg and boxes3d.json.
- A video run saves annotated.mp4, boxes3d.jsonl with detections per frame, and coordinates.json.
- Each cuboid includes the geometric center in meters, length/width/height in meters, directed yaw about camera Y, eight corners in XYZ, and front/rear face centers and pixel projections.
- Camera axes are X right, Y down and Z forward. Vehicle front points along +X at zero yaw. Camera coordinates can be converted to drone coordinates using measured camera mounting and gimbal pose.

See the [3D benchmark report](results/3d-benchmark/REPORT.md) and [video replay](results/3d-benchmark/replay/annotated.mp4). The road-trained model assumes cars are upright in the camera frame and estimates depth from a single RGB image. Validate the output against measured distances and headings at your actual inspection angle before using it to guide flight. The 180-degree yaw error is especially important because flipping front and rear can preserve box overlap.

Recreate the environment with the install commands below. To reproduce the 3D benchmark:

    .venv/bin/python -m inspection.evaluate3d --output results/3d-repeat --with-video

## Earlier camera aim experiment

The independent image-space prototype below remains available via inspection.run. The default 3D path uses the full-vehicle checkpoint directly.

This project handles the close pass after the aerial survey has identified a target car. It detects the car, estimates which end faces the camera, and looks for a plate inside the selected car's box. It saves image coordinates and annotated results for review or integration with the separate plate OCR project.

YOLO26s detects cars. ByteTrack keeps a selected vehicle ID through the clip. A separate vehicle part checkpoint uses headlights, grille, bumpers, taillights, and trunk as evidence for front or rear. The plate detector places the camera aim point directly on a detected plate. When there is no unique plate detection, the strongest supported end landmark provides an approximate aim point for inspection. Aim coordinates are in pixels in the original frame. This module produces no world pose or drone control commands.

A still image produces a capture candidate when there is a supported front or rear view, one plate inside the selected vehicle crop, and a plate width of at least 48 pixels. In video the same selected track and end must meet these conditions for three consecutive frames before a crop is saved. The width setting is a starting heuristic. It has no guarantee of plate legibility. The replay saves the widest qualifying crop for each observed end. A lost target retains its ID and never automatically switches to a neighboring car.

## Verified examples

- [Real aerial parking scene](results/aerial-example/annotated.jpg) and [candidate plate crop](results/aerial-example/plate-candidate.png). The image comes from Figure 6(a) in the [MIMOS publication](https://ojs.bonviewpress.com/index.php/AIA/article/download/421/235/18903). The source frame already contains magenta plate markers drawn by the paper's authors. The new overlay is the cyan selected car box, magenta vehicle part boxes, green plate prediction, and white aim cross.
- [KITTI video replay](results/kitti-demo/annotated.mp4), [per-frame tracking and aim results](results/kitti-demo/frames.json), and [saved plate crop](results/kitti-demo/best-rear-plate.png).
- [Viewpoint and tracking report](results/benchmark/REPORT.md) and [per-vehicle scores](results/benchmark/metrics.csv). The KITTI viewpoint benchmark supplies annotated car boxes and measures front and rear estimates on 48 crops. Side views are included to expose false end calls. The 24-frame tracking replay uses vehicle detections and starts from a selected car.

The dataset camera views differ from a real drone approach. The aerial example is a qualitative check. To measure your deployment accuracy, label close-pass frames from multiple flights for expected front or rear, selected vehicle, and plate visibility. The pilot should also record how often the plate is large and sharp enough to read.

## Run

The project includes an isolated CPU environment. To recreate it from scratch:

    python3 -m venv .venv
    .venv/bin/pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python -m inspection.prepare

The prepare command fetches the weights, samples labeled KITTI frames using ZIP byte ranges, builds the short demo clip, and extracts the published aerial figure. If you only need the models for your own files, use inspection.prepare with --models-only.

To inspect selected cars in the included examples:

    .venv/bin/python -m inspection.run data/mimos-aerial.png --target .76 .65 --output results/aerial-repeat
    .venv/bin/python -m inspection.run data/kitti-demo.mp4 --target .5184 .7474 --output results/kitti-repeat
    .venv/bin/python -m inspection.evaluate --demo-results results/kitti-repeat --output results/eval-repeat

Use a fresh output directory per run. The target is a normalized x/y point inside the car in the first frame, with 0 at the top or left and 1 at the bottom or right. A single detected car can be selected automatically. Overlapping candidates or a missing first-frame track leave the target unset. For a live deployment the same inputs can come from the operator or from the survey-to-inspection handoff.

Image results include annotated.jpg, result.json, and the plate-candidate crop if the gate passes. Video results include annotated.mp4, frames.json, summary.json, and the saved front or rear plate crops. The JSON includes detection boxes in xyxy order, part confidence, view, aim_xy, and the capture status. Send a saved plate crop to the OCR project for transcription. Fine-tuning the vehicle part or plate detector would require labels from the intended inspection camera.
