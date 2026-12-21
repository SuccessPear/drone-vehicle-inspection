"""Fine-tune a DOTA-pretrained Ultralytics OBB checkpoint on the DroneVehicle RGB train split.

Run `python -m benchmark.prepare_train` first. The best checkpoint (chosen on the
train-derived monitor split) is copied to models/<name>.pt for `benchmark.run`.
"""
import argparse
import json
import shutil

from ultralytics import YOLO

from benchmark.prepare import ROOT, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', required=True, help='Starting checkpoint in models/, e.g. yolo11n-obb.pt')
    parser.add_argument('--name', required=True, help='Output checkpoint name, e.g. yolo11n-obb-dv640')
    parser.add_argument('--data', default='data/dronevehicle-yolo/dataset.yaml')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--fraction', type=float, default=1.0, help='Train-image fraction (smoke tests)')
    args = parser.parse_args()
    target = ROOT / 'models' / f'{args.name}.pt'
    run_dir = ROOT / 'results' / 'train' / args.name
    if target.exists() or run_dir.exists():
        raise SystemExit(f'{target} or {run_dir} already exists')
    start = ROOT / 'models' / args.weights
    settings = dict(data=str(ROOT / args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                    device=args.device, workers=args.workers, fraction=args.fraction, seed=0, deterministic=False,
                    # Nadir drone views: orientation and mirror symmetry are label-preserving.
                    degrees=180.0, flipud=0.5, fliplr=0.5,
                    project=str(run_dir.parent), name=args.name, exist_ok=False, plots=True)
    YOLO(str(start)).train(**settings)
    best = run_dir / 'weights' / 'best.pt'
    shutil.copy2(best, target)
    (run_dir / 'provenance.json').write_text(json.dumps({
        'start_checkpoint': args.weights, 'start_sha256': digest(start),
        'output_checkpoint': str(target.relative_to(ROOT)), 'output_sha256': digest(target),
        'dataset_summary': json.loads((ROOT / args.data).parent.joinpath('summary.json').read_text()),
        'settings': settings}, indent=2))
    print(f'Saved {target}', flush=True)


if __name__ == '__main__':
    main()
