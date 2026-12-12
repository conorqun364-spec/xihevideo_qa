"""Opt-in real CPU runtime smoke; synthetic images and random weights, NO training.

Run with a training environment or --runtime-path to an isolated package target.
Creates only the explicitly requested new output directory. No network weights.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime-path', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    if args.runtime_path:
        sys.path.insert(0, str(args.runtime_path.resolve()))
    import numpy as np
    import onnx
    import onnxruntime as ort
    import yaml
    from PIL import Image
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.nn.tasks import yaml_model_load
    from xihevideo_causal_qa.road_training.dataset import prepare_mio
    from xihevideo_causal_qa.road_training.runtime import evaluate, export, train

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    images = root / 'raw'
    images.mkdir()
    rows = []
    for index in range(30):
        key = f'{index:08d}'
        image = np.random.default_rng(index).integers(0, 256, (64, 96, 3), dtype=np.uint8)
        Image.fromarray(image).save(images / f'{key}.png')
        rows.extend([f'{key},pedestrian,0,0,9,19', f'{key},car,20,20,39,39'])
    annotations = root / 'gt_train.csv'
    annotations.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    data = prepare_mio(images, annotations, root / 'dataset', allow_image_split=True)
    native_data = check_det_dataset(str(data / 'dataset.yaml'), autodownload=False)
    assert Path(native_data['train']).resolve() == data / 'train.txt'
    configuration = yaml_model_load('yolo26n.yaml')
    configuration['nc'] = 2
    custom = root / 'yolo26n-road.yaml'
    custom.write_text(yaml.safe_dump(configuration), encoding='utf-8')
    detector = YOLO(str(custom), task='detect')
    detector.model.names = {0: 'person', 1: 'vehicle'}
    weights = root / 'random-road.pt'
    detector.save(str(weights))
    dry_run = train(data, None, root / 'unstarted-training', dry_run=True,
                    model=str(weights), device='cpu', epochs=1, batch=1, imgsz=64)
    assert not (root / 'unstarted-training').exists()
    evaluation = evaluate(data, str(weights), root / 'evaluation', label_space='road', device='cpu', imgsz=64, batch=2)
    bundle = export(str(weights), root / 'bundle', imgsz=64)
    onnx_path = root / 'bundle' / 'model.onnx'
    onnx.checker.check_model(str(onnx_path))
    session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    tensors = session.run(None, {session.get_inputs()[0].name: np.zeros((1, 3, 64, 64), dtype=np.float32)})
    result = dict(status='passed', trained=False, accuracy_verified=False, images=evaluation['images'],
                  dataset_loader='ultralytics.check_det_dataset', runtime=evaluation['runtime'],
                  dry_run=dry_run['status'], evaluation_status=evaluation['status'],
                  export_status=bundle['status'], onnx_runtime_shapes=[list(tensor.shape) for tensor in tensors])
    (root / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
