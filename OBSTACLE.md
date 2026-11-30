# 도로장애물 검출 (YOLOv8n)

도로장애물 모델 단독 실행 및 통합 시스템 연결 안내.

## 파일

- `obstacle_best.pt`: 학습 완료 후 `best.pt`를 이름 변경하여 배치
- `obstacle_detect.py`: 이미지/영상 단독 검출, 결과 저장
- `detect_system.py`: 팀의 통합 실행 코드 (기존 파일)

## 클래스

| ID | 이름 | 설명 | 위험 후보 |
|---:|---|---|---|
| 0 | dynamic_obstacle | 사람, 동물 모형 | 예 |
| 1 | static_obstacle | 쓰레기봉투, 표지판, 라바콘, 상자, 돌 | 예 |
| 2 | pothole | 포트홀 | 예 |
| 3 | normal_road | 보수된 포트홀, 맨홀 | 아니오 |

모델은 AI Hub 도로장애물/표면 데이터의 73,436쌍 정제 결과를 사용하도록 구성되었다. Train 58,014장, Val 7,991장, Test 7,431장. 실제 성능은 학습 완료 후 평가 결과로 기록한다. 개별 낙석/상자 등의 세부 클래스는 구분하지 않는다.

## 단독 실행 (PowerShell)

```powershell
python -m pip install ultralytics opencv-python
python obstacle_detect.py --source test.mp4 --show
python obstacle_detect.py --source test.jpg --include-normal
python obstacle_detect.py --source test.mp4 --device cpu
```

기본 모델은 실행 스크립트와 같은 폴더의 `obstacle_best.pt`이다. `--model`로 다른 경로를 지정할 수 있다. CUDA 사용 가능 시 GPU를 사용하고, 아니면 CPU를 사용한다. `--conf` 기본값은 0.3이며, 결과는 `runs/obstacle_test` (이름 충돌 시 번호 증가) 아래에 저장된다. `--include-normal`은 정상 노면까지 표시하는 검사용 옵션이다. Colab에서는 `--show`를 생략한다.

## 통합 실행

통합 시스템의 `IGNORE_OBSTACLE_KEYWORDS`에 `normal_road`를 추가한 뒤 실행한다.

```python
IGNORE_OBSTACLE_KEYWORDS = ("crack", "크랙", "manhole", "맨홀", "filled", "보수", "normal_road")
```

```powershell
python detect_system.py --source test.mp4 --abnormal-model abnormal_best.pt --obstacle-model obstacle_best.pt --show
```

통합 시스템은 위험 후보 격자 셀만 crop하여 장애물 모델에 입력한다. 기존 코드에서는 장애물 미검출 시 `pass`로 기록하며, 이것은 안전 확정이 아니다. 정상 노면은 위험 대상에서 제외된다. 실제 CCTV 영상에서 검출 성능 및 임계값을 검증해야 한다.

## 저장소 관리

모델과 코드, 학습 설정 및 성능 보고서를 공유하되 AI Hub 데이터의 이용 조건과 가중치 공유 조건을 먼저 확인한다. 원본/정제 데이터셋, 전체 runs 폴더, 학습 재개용 last.pt는 별도 보관한다. 학습 설정 파일의 개인 PC 경로는 공유 전에 상대경로/예시로 변경한다.
