"""Export an OBB checkpoint to ONNX and TensorRT FP16/INT8 engines (edge deployment formats).

TensorRT engines are tied to the GPU and TensorRT version that built them: these engines measure
format-level speed/accuracy effects on this machine. Rebuild on the Jetson with the same command.
INT8 calibration uses the train-derived monitor split, never the evaluation manifests.
Needs `tensorrt`, `onnx`, `onnxslim` importable (e.g. PYTHONPATH=.extras-trt).
"""
import argparse
import shutil

from ultralytics import YOLO

from benchmark.prepare import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', help='Checkpoint file in models/')
    parser.add_argument('--imgsz', type=int, required=True)
    parser.add_argument('--formats', nargs='+', default=['onnx', 'fp16', 'int8'], choices=['onnx', 'fp16', 'int8'])
    parser.add_argument('--calibration-data', default='data/dronevehicle-yolo/dataset.yaml')
    parser.add_argument('--device', default='0')
    parser.add_argument('--workspace', type=float, default=4, help='TensorRT builder workspace (GiB)')
    args = parser.parse_args()
    source = ROOT / 'models' / args.checkpoint
    stem = source.stem
    for fmt in args.formats:
        target = ROOT / 'models' / f'{stem}@{args.imgsz}-{fmt}.{"onnx" if fmt == "onnx" else "engine"}'
        if target.exists():
            print(f'Exists, skipping: {target}', flush=True)
            continue
        model = YOLO(str(source))
        if fmt == 'onnx':
            out = model.export(format='onnx', imgsz=args.imgsz, simplify=True, dynamic=False)
        else:
            extra = dict(int8=True, data=str(ROOT / args.calibration_data), fraction=1.0) if fmt == 'int8' else dict(half=True)
            out = model.export(format='engine', imgsz=args.imgsz, device=args.device, workspace=args.workspace, **extra)
        shutil.move(out, target)
        print(f'Saved {target}', flush=True)
    for leftover in (ROOT / 'models').glob(f'{stem}.onnx'):
        leftover.unlink()


if __name__ == '__main__':
    main()
