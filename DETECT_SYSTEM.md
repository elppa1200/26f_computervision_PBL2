# 식별 시스템 (detect_system.py)

담당: 홍진협 / 브랜치: `SYSTEM_HJH`

학습 완료 모델을 연결하여 도로 위 위험 지점을 식별하는 통합 코드.
모델 학습·데이터 정제는 범위 외, 학습된 `.pt` 파일만 입력으로 사용.

## 1. 동작 흐름

1. 비정상주행 모델로 차량 검출·추적 (ByteTrack, 차량별 ID 유지)
2. 화면을 n×m 격자로 분할, 비정상주행 차량 위치(BBox 하단 중앙)를 셀별 누적
3. `--window`초 안에 서로 다른 차량 `--min-vehicles`대 이상 같은 셀에서 비정상주행 발생 시 위험 후보로 판정
4. 위험 후보 셀 영역만 잘라 도로장애물/표면 모델로 스캔
5. 장애물 확인 시 해당 셀·장애물 빨간 BBox 표시, 로그·스냅샷 저장
6. 장애물 미확인 시 패스 (로그에 `pass`로만 기록)

차로 위반 모델(`--lane-model`)은 선택 입력. 지정 시 차로 위반 차량도 비정상주행 이벤트로 함께 누적.

## 1-1. 비정상주행 궤적 방식 (`--lanes`, 이예은 추가)

비정상주행은 사진 한 장이 아니라 **시간에 따른 움직임**이라서, 비정상주행 `.pt` 모델 대신
차량 궤적을 카메라별 차선과 비교해 판정하는 방식을 추가함. 기존 모델 방식(`--abnormal-model`)도 그대로 동작.

1. COCO 사전학습 YOLO(`--vehicle-model`, 기본 `yolov8m.pt`)로 차량만 검출 + ByteTrack 추적
2. `anomaly/online.py` 판정기가 차량마다 차선 기준 위치를 계산해 이벤트 판정
   - `lane_change` 차로변경, `solid_cross` 실선 넘음, `multi_lane_change` 4초 안 2회 이상 차로변경
   - `straddle` 차선 물기(실험용, 정상 차로변경과 구분이 안 돼 기본 누적 제외)
   - `swerve` 급회피, `hard_brake` 급감속, `stop` 정지 (`anomaly/motion.py`, 차선 없이도 동작)
     - 원근 보정: 옆 속도는 '차로폭/초', 앞 속도는 '차 길이(박스 높이)/초'. 커브에서는 매 순간 도로 방향 기준
     - 급회피 옆 속도 0.6 이상 / 급감속 1초 안 2.0 이상·절반 이상 감소 / 정지 2초 이상
     - 화면 절반 이상 차량이 느리면 정체로 보고 급감속·정지 판정 중지, 화면 가장자리에 잘린 박스는 제외
     - 기준값은 AI Hub 정상 차량 오탐 1~2% 이하가 되도록 정함 (급회피 정답 라벨이 없음).
       직진 0%, 정상 차로변경 0.8%, 배경 1.2% 오탐 / 2개 차로 연속 변경 42.5% 검출
3. 이벤트가 **발생한 위치**(선을 넘은 지점)를 격자 셀에 누적 → 이후 흐름은 동일

검증: AI Hub 국도 CCTV 정답 궤적 700클립을 프레임 순서대로 넣었을 때
차로 유지 유형(n2·n4·n6) 93~100%, 1회 변경 유형 대부분 70~94%, 2회 연속 변경(an5) 90% 일치. 프레임당 약 3ms(CPU).

```bash
# 1) 카메라 차선 설정 만들기 (영상 첫 프레임에 마우스로 찍기, 카메라당 한 번)
python -m anomaly.lane_tool draw test.mp4 cams/test.json
python -m anomaly.lane_tool show test.mp4 cams/test.json --out lanes_check.jpg   # 확인

# 2) 실행
python detect_system.py --source test.mp4 --lanes cams/test.json \
    --obstacle-model obstacle_best.pt
```

추가 출력 `anomaly_events.csv`: `frame, time_sec, track_id, type, x, y, line_id, direction, solid, yellow, v_lat, speed_before, speed_now, stopped_s`
(이상주행 이벤트 전체 기록, 격자 누적 여부와 무관). 영상의 주황 박스 라벨은 `LANE/SOLID/MULTI/STRADDLE/SWERVE/BRAKE/STOP #ID`.

추가 옵션: `--vehicle-conf 0.1`(ByteTrack이 낮은 점수 박스도 쓰므로 낮게), `--anomaly-types`(누적할 이벤트), `--flag-hold 2`(이상 차량 표시 유지 초)

## 2. 입력

- `--source` : 테스트 영상 경로 (웹캠은 번호)
- `--abnormal-model` : 국도 CCTV 비정상주행 모델 `.pt` (이예은)
- `--obstacle-model` : 도로장애물/표면 모델 `.pt` (배한원)
- `--lane-model` : 차로 위반 모델 `.pt` (박인범, 선택)

## 3. 실행

```bash
pip install ultralytics opencv-python

python detect_system.py --source test.mp4 \
    --abnormal-model abnormal_best.pt \
    --obstacle-model obstacle_best.pt

# 차로 위반 모델 포함, 실시간 창 표시
python detect_system.py --source test.mp4 \
    --abnormal-model abnormal_best.pt \
    --obstacle-model obstacle_best.pt \
    --lane-model lane_best.pt --show
```

Colab에서는 `--show` 제외 (창 표시 불가).

## 4. 출력 (`--out-dir`, 기본 `runs/detect_system/`)

- `output.mp4` : 결과 영상
  - 주황 박스: 비정상주행 차량 (`클래스명 #ID`)
  - 보라 박스: 차로 위반 차량
  - 노란 셀: 비정상주행 발생, 기준 미달
  - 빨간 셀 + `HAZARD`: 위험 지점 확정, 내부 빨간 박스는 검출 장애물
- `events.csv` : 이벤트 로그
  - `frame`, `time_sec` : 발생 시점
  - `event` : `hazard`(장애물 확인) / `pass`(미확인)
  - `cell` : 셀 위치 (행-열, 0부터)
  - `vehicle_ids` : 판정에 쓰인 차량 ID (A=비정상주행, L=차로 위반)
  - `obstacle`, `conf`, `box` : 장애물 클래스·신뢰도·좌표
  - `snapshot` : 위험 시점 원본 프레임 경로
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

## 6. 클래스 이름 맞추기

실행 시 아래 두 줄이 먼저 출력됨. 의도한 클래스가 들어갔는지 확인 필요.

```
비정상주행 클래스: [...]
위험 장애물 클래스: [...]
```

- 비정상주행 모델: 클래스 이름이 `an`으로 시작하거나 `abnormal`/`비정상` 포함 시 비정상으로 판별 (AI Hub 라벨 `an1`~`an7` 기준, `n1`~`n7` 정상은 제외)
  - 이름 규칙이 다를 경우 `--abnormal-classes an1,an2,...` 로 직접 지정
- 장애물 모델: 전체 클래스를 위험으로 처리, 단 `crack`/`크랙`/`manhole`/`맨홀`/`filled`/`보수` 포함 클래스 제외 (차량이 피하지 않는 노면 요소)
  - 제외 목록은 코드 상단 `IGNORE_OBSTACLE_KEYWORDS` 수정
- 차로 위반 모델: 검출 전체를 위반 이벤트로 처리

## 7. 동작 확인

- COCO 기본 모델(yolov8n.pt)을 대체 모델로 연결한 임시 영상 테스트 완료: 추적·셀 누적·스캔·빨간 BBox·events.csv·스냅샷 저장 정상
- 실제 학습 모델 기준 정확도·기준값 검증은 미실시

## 8. 미정 사항

- 데이터 정제 코드(parsing.zip) 기준 최종 클래스 이름 미확인. 위 키워드 규칙과 다르면 `--abnormal-classes` 또는 코드 상단 설정값 수정
- 차로 위반 모델 연동 방식 미확정. 현재는 비정상주행과 동일하게 누적하는 방식
- 같은 차량이 두 모델에 동시 검출 시 2대로 집계 가능 (A·L ID 별도)
- 장애물 스캔은 셀 영역 crop 기준. 원거리 소형 장애물은 crop 확대 효과로 검출 유리, 전체 프레임 대비 문맥 손실 가능
