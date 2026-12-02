# 식별 시스템 (detect_system.py)

담당: 홍진협 / 브랜치: `SYSTEM_HJH`

차선 JSON 수동 라벨링 없이 학습된 모델과 모션 규칙만으로 도로 위 위험 지점을 식별하는 통합 코드.

## 1. 동작 흐름

1. 차량 검출·추적 (`--vehicle-model`, 기본 `yolov8m.pt`, 고속 처리 시 `yolov8s.pt`) + ByteTrack ID 유지
2. **차로 위반 모델 + 모션 규칙 통합 식별** (차선 JSON 불필요):
   - **차로 위반 모델(`lane_violation.pt`)**: `violation_vehicle`, `danger_vehicle` 검출 (`normal_vehicle` 제외)
   - **모션 기반 식별 규칙(`MotionRuleDetector`)**: 차량 궤적만으로 `swerve`(급회피), `hard_brake`(급감속), `stop`(정지) 판정 (정체 구간 자동 억제)
   - 동일 차량은 IoU 매칭으로 통합 ID(`V{id}`) 부여해 중복 집계 방지
3. `--window`초 안에 서로 다른 차량 `--min-vehicles`대 이상 같은 지점 반경(`--roi-radius`)에서 위반·이상주행 발생 시 해당 위치에 **동적 ROI** 설정
4. 설정된 ROI 영역만 잘라 장애물 모델(`obstacle_best.pt`)로 집중 스캔 (`normal_road` 등 정상 노면 제외, `--roi-scan-sec` 동안 가림 대비 검증)
5. 장애물 확인 시 빨간 ROI·장애물 BBox·상단 경보 배너 표시, `events.csv`·`alerts.json`·스냅샷 저장
6. 검증 시간 내 장애물 미확인 시 패스 (`events.csv`에 `pass` 기록 후 `--cooldown` 대기)

## 1-1. JSON 없이 동작하는 모션 식별 규칙 (`MotionRuleDetector`)

차선 수동 라벨링(`--lanes` JSON) 없이도 차량 추적(ByteTrack) 궤적만으로 3가지 이상주행을 함께 판별합니다:

- `swerve` (급회피): 직전 진행 방향 대비 최근 0.4초 횡방향 이탈 속도가 `0.6` 차로폭/초 이상 (차로폭 = `2 * 박스폭` 추정)
- `hard_brake` (급감속): 최근 1초 최고 속도(`>= 1.5` 차길이/초) 대비 `2.0` 이상 & `50%` 이상 급감속
- `stop` (정지): 속도 `0.25` 차길이/초 미만 상태가 `2.0`초 이상 지속
- 정체 구간 억제: 화면 내 차량 50% 이상이 느리면(`speed < 0.8`, 최소 3대) 급감속·정지 판정 자동 중지

추가 옵션: `--vehicle-conf 0.15`, `--anomaly-types swerve,hard_brake,stop`, `--flag-hold 2`

## 2. 입력

- `--source` : 테스트 영상 경로 (웹캠은 번호)
- `--vehicle-model` : 차량 검출·추적 모델 `.pt` (기본 `yolov8m.pt`, 고속 처리 시 `yolov8s.pt`)
- `--lane-model` : 차로 위반 모델 `.pt` (기본 `lane_violation.pt`, 비활성화 시 `none`)
- `--obstacle-model` : 도로장애물/표면 모델 `.pt` (기본 `obstacle_best.pt`)

## 3. 실행

```bash
pip install -r requirements.txt

# 기본 실행 (차선 JSON 없이 yolov8m.pt + lane_violation.pt + obstacle_best.pt + 모션 규칙 실행)
python detect_system.py --source test.mp4 --show

# 경량 차량 모델(yolov8s.pt) 사용
python detect_system.py --source test.mp4 --vehicle-model yolov8s.pt --show
```

Colab에서는 `--show` 제외 (창 표시 불가).

## 4. 출력 (`--out-dir`, 기본 `runs/detect_system/`)

- `output.mp4` : 결과 영상
  - 주황 박스: 모션 규칙 이상주행 차량 (`SWERVE/BRAKE/STOP #ID`)
  - 보라 박스: 차로 위반 차량 (`violation_vehicle` / `danger_vehicle`)
  - 노란 박스: 위반 누적 모니터링 지점 (`HOTSPOT n/K`)
  - 주황빛 노랑 박스: 동적 ROI 장애물 검증 스캔 중 (`ROI SCAN #ID`)
  - 빨간 ROI + 상단 배너: 위험 지점 확정 (`HAZARD ROI`), 내부 빨간 박스는 검출 장애물
- `events.csv` : ROI 트리거·장애물 판정 로그 (`frame`, `time_sec`, `event`, `cell`, `vehicle_ids`, `obstacle`, `conf`, `box`, `snapshot`, `roi_box`)
- `motion_events.csv` : 모션 규칙(`swerve`, `hard_brake`, `stop`) 이벤트 로그
- `alerts.json` : 위험 확정 경보 내역 JSON (대응 절차 연계용)
- `snapshots/` : 위험 시점 프레임 이미지

## 5. 조정 가능한 값

- `--grid 4x6` : 격자 크기 (행x열). 셀이 작을수록 위치 정밀, 차량 누적은 어려워짐
- `--window 5` : 누적 시간 창(초)
- `--min-vehicles 3` : 위험 판정 최소 차량 수. 차량 적은 영상은 2로 하향
- `--cooldown 3` : 같은 셀 재스캔 대기(초)
- `--hold 3` : 위험 표시 유지(초)
- `--pad 0.5` : 스캔 영역을 셀 크기 대비 확장하는 비율. 장애물이 셀 경계에 걸리는 경우 대비
- `--conf 0.3`, `--obstacle-conf 0.3` : 검출 신뢰도 기준
- `--device` : 기본값 GPU(0) 자동, 없으면 cpu

기준값(K, T 등)은 실험으로 근거 제시 필요. `events.csv`의 hazard/pass 비율로 비교 가능.

## 6. 클래스 필터링 기준

실행 시 모델별 선택 클래스가 출력됩니다:

- 차로 위반 모델(`lane_violation.pt`): `violation`/`danger`/`위반`/`위험` 포함 클래스만 집계 (`normal_vehicle` 제외, `--lane-classes`로 직접 지정 가능)
- 장애물 모델(`obstacle_best.pt`): `normal`/`정상`/`crack`/`크랙`/`manhole`/`맨홀`/`filled`/`보수` 포함 클래스 제외 (`dynamic_obstacle`, `static_obstacle`, `pothole`만 위험으로 처리, `--obstacle-classes`로 직접 지정 가능)

## 7. 참고 사항

- 동적 ROI 스캔은 `--roi-scan-sec`(기본 1.5초) 동안 `--roi-scan-stride`(기본 3프레임) 간격으로 수행해 통과 차량에 의한 장애물 일시 가림에 대응합니다.
- 실제 연속 CCTV 테스트 영상 기준의 기준값(`--window`, `--min-vehicles`, `--conf`) 튜닝이 추가로 필요합니다.
