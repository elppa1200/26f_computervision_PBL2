"""Standalone road-obstacle inference (image/video), independent of vehicle tracking."""
import argparse
from pathlib import Path

BASE = Path(__file__).resolve().parent
EXPECTED = {0: 'dynamic_obstacle', 1: 'static_obstacle', 2: 'pothole', 3: 'normal_road'}
HAZARD_IDS = (0, 1, 2)


def select_classes(names, include_normal=False):
    names = dict(enumerate(names)) if isinstance(names, (list, tuple)) else dict(names)
    if names != EXPECTED:
        raise ValueError(f'모델 클래스 불일치: {names}. 도로장애물 4클래스 모델을 지정하세요.')
    return list(EXPECTED) if include_normal else list(HAZARD_IDS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, help='이미지, 동영상 또는 이미지 폴더 경로')
    p.add_argument('--model', type=Path, default=BASE / 'obstacle_best.pt')
    p.add_argument('--conf', type=float, default=0.3)
    p.add_argument('--device', default=None, help='0: NVIDIA GPU, cpu: CPU (기본 자동)')
    p.add_argument('--show', action='store_true', help='화면 표시 (로컬 환경)')
    p.add_argument('--include-normal', action='store_true', help='정상 노면도 검출 결과에 표시 (검사용)')
    p.add_argument('--out-dir', type=Path, default=BASE / 'runs')
    args = p.parse_args()
    if not 0 < args.conf <= 1:
        p.error('--conf는 0보다 크고 1 이하여야 합니다.')
    source = Path(args.source).expanduser().resolve()
    if not source.exists():
        p.error(f'입력 경로가 없습니다: {source}')
    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        p.error(f'모델 파일이 없습니다: {model_path}')

    import torch
    from ultralytics import YOLO

    device = args.device if args.device is not None else ('0' if torch.cuda.is_available() else 'cpu')
    if device != 'cpu' and not torch.cuda.is_available():
        p.error('CUDA GPU를 사용할 수 없습니다. --device cpu 또는 CUDA 환경을 확인하세요.')
    model = YOLO(str(model_path))
    classes = select_classes(model.names, args.include_normal)
    print('모델:', model_path, flush=True)
    print('장치:', device, '| 표시 클래스:', [EXPECTED[i] for i in classes], flush=True)
    if args.include_normal:
        print('정상 노면은 검사용으로 표시되며 위험 장애물이 아닙니다.', flush=True)

    results = model.predict(source=str(source), imgsz=640, conf=args.conf,
                            classes=classes, device=device, stream=True,
                            show=args.show, save=True, verbose=False,
                            project=str(args.out_dir.resolve()), name='obstacle_test',
                            exist_ok=False)
    count = 0
    hazards = 0
    for result in results:
        count += 1
        if result.boxes is not None:
            hazards += sum(int(i) in HAZARD_IDS for i in result.boxes.cls.cpu().tolist())
        if count % 100 == 0:
            print(f'처리: {count:,} 프레임/이미지', flush=True)
    if not count:
        raise RuntimeError('처리된 이미지/프레임이 없습니다. 입력 파일을 확인하세요.')
    print(f'완료: {count:,} 프레임/이미지, 위험 검출 누적 {hazards:,}건')
    print('결과 저장:', model.predictor.save_dir)
    print('검출 누적 건수는 프레임별 합계이며 고유 장애물 수가 아닙니다.')


if __name__ == '__main__':
    main()
