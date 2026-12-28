# 3차원 LiDAR 차종 인식 시연 (PV-RCNN++)

LiDAR 점군에서 차량을 찾아 소형, 대형, 이륜 세 가지로 나눕니다.
프레임마다 정답과 맞춰 보면서 무엇을 맞히고 무엇을 틀렸는지 확인하는 Windows 앱입니다.
경기도기술개발사업 「4D 레이더 점군 차량 검출과 분류」 과제에서 쓴 모델을 그대로 띄웁니다.

> **English** — Desktop demo for 3D LiDAR vehicle-type detection (small / large / two-wheeler) with
> PV-RCNN++ on Waymo Open Dataset segments. Two modes: replay of saved predictions, and live GPU
> inference with the bundled checkpoint. Shows a BEV point-cloud view, the five reference cameras,
> a per-object IoU / TP / FP / FN table, and running AP for the segment. Dataset samples are not
> redistributed here — see [data/ 준비](#data-준비).

![클래스별 색으로 본 검출 결과](docs/screenshot.png)

---

## 만든 이유

검출기 네 종류를 같은 데이터로 같은 기준에서 비교했습니다. 네 결과가 거의 같았고,
가장 높은 것과 낮은 것의 차이가 0.8%p였습니다. 평균만 봐서는 왜 그런지 알 수 없어서,
틀린 프레임을 하나씩 열어 보려고 이 앱을 만들었습니다.

아예 못 찾은 것과 찾긴 했는데 박스가 어긋난 것을 나눠 세어 보니 뒤쪽이 더 많았습니다.
그래서 검출기를 바꾸는 대신 예측 박스를 보정하는 단계를 따로 넣었습니다.

아래는 오검출이 하나 섞인 프레임입니다. 이륜차를 점수 0.31로 잡았는데 IoU는 0.00입니다.

![판정별 색(TP/FP/FN)으로 본 같은 화면](docs/screenshot_states.png)

## 결과

시험셋 1,298프레임, Waymo LEVEL_1, IoU 0.7, PV-RCNN++ `best5` 기준 AP(%)입니다.
11방향 최적화가 예측 박스 보정을 거친 최종 출력입니다.

| 반경 | 출력 | 소형 | 대형 | 이륜 | **mAP** |
|---|---|---:|---:|---:|---:|
| **10 m** | 보정 없음 | 97.1 | 88.3 | 68.7 | **84.7** |
| | 11방향 최적화 | 97.5 | 88.3 | 74.7 | **86.8** |
| **20 m** | 보정 없음 | 96.7 | 86.1 | 74.5 | **85.8** |
| | 11방향 최적화 | 97.6 | 95.1 | 86.9 | **93.2** |
| **30 m** | 보정 없음 | 93.9 | 83.0 | 75.4 | **84.1** |
| | 11방향 최적화 | 96.5 | 89.6 | 88.7 | **91.6** |

보정으로 반경 20 m에서 이륜 12.4%p, 대형 9.0%p를 되찾았습니다. 과제 목표는 mAP 92%였습니다.

## 화면 구성

- **왼쪽** BEV 점군. 실선은 검출 결과, 점선은 정답(GT)입니다. 점이 진할수록 높이가 높고,
  회색 점선은 점이 모자라 채점에서 뺀 객체입니다.
- **오른쪽 위** 카메라 5대. 실제 장착 위치대로 배치했습니다. 보기 편하라고 띄우는 것이고,
  검출에는 쓰지 않습니다.
- **오른쪽 가운데** 그 프레임의 객체별 점수, 거리, 크기, IoU, 판정.
- **오른쪽 아래** 왼쪽은 보고 있는 세그먼트의 누적 AP로 프레임을 넘길 때마다 다시 계산합니다.
  오른쪽은 시험셋 전체 결과입니다.

위쪽 막대에서 바꿀 수 있습니다.

- **거리 폴더 / 세그먼트** 평가 반경(10, 20, 30 m)과 장면
- **표시 점수 ≥** 점수 문턱값. 올리면 오검출이 줄고 놓침이 늡니다
- **모드** `저장된 추론 결과` 또는 `실시간 추론 (GPU)`
- **색** `클래스별 색` 또는 `판정별 색 (TP/FP/FN)`
- **정답(GT) 표시** 켜고 끄기

←/→ 키로 프레임을 넘기고, Space 키로 재생하거나 멈춥니다.

## 실행

### 1) 저장된 결과로 보기 (GPU 없어도 됩니다)

```
run_demo.bat
```

Python 3.10 이상을 찾고, 없으면 python.org에서 받아 사용자 계정에만 설치합니다.
이어서 이 폴더 안에 `.venv`를 만들고 `requirements.txt`를 설치한 뒤 앱을 띄웁니다.
시스템 Python이나 conda base는 건드리지 않습니다.

### 2) 실시간 GPU 추론 (NVIDIA GPU 필요)

```
setup_live_gpu.bat     (한 번만, 인터넷 필요, 약 3 GB)
run_demo.bat
```

설치 스크립트가 드라이버를 확인하고 `gpu_env`를 따로 만들어 `requirements_gpu.txt`를 설치합니다.
마지막으로 번들 모델을 데모 프레임 몇 장에 돌려 저장된 결과와 맞는지 확인합니다
(`tools/live_selftest.py`). 끝나면 앱에서 모드를 `실시간 추론 (GPU)`으로 바꾸면 됩니다.

CUDA 확장은 Python 3.10, Windows x64, sm_75·86·89(RTX 20·30·40 계열)로 미리 빌드해 두었습니다.
다른 환경에서는 OpenPCDet을 직접 빌드해야 합니다.

## data/ 준비

이 저장소에는 데이터가 들어 있지 않습니다. Waymo Open Dataset은 재배포할 수 없습니다.
데이터 없이 실행하면 앱이 어디에 무엇을 넣어야 하는지 알려 주고 종료합니다.

구조는 다음과 같습니다.

```
data/
  10m/ 20m/ 30m/                  <- 평가 반경별 폴더
    <segment_name>/
      frames/   tr_<segment>_<timestamp>.npz     점군 한 프레임
      cam/      tr_<segment>_<timestamp>_<1..5>.jpg
      calib.json
      labels.json
      pred_pvpp_best5.pkl         저장된 추론 결과 (없으면 실시간 모드만 동작)
```

개발할 때는 반경마다 세그먼트 5개씩 모두 355프레임을 썼습니다(10 m 145, 20 m 103, 30 m 107).
카메라 번호는 Waymo 규약을 따릅니다. 1 전방, 2 전방 좌측, 3 전방 우측, 4 측면 좌측, 5 측면 우측.

## 저장소 구성

```
demo_app.py            앱 본체 (PyQt5 + pyqtgraph)
scoring.py             IoU 매칭과 AP 계산 (직접 구현)
live_infer.py          GPU 실시간 추론 래퍼
tools/live_selftest.py 설치 직후 자가진단
tools/record_demo.py   시연 영상 녹화
model/
  best5.pth            학습된 가중치 (54 MB)
  pvpp_demo.yaml       추론 전용으로 합친 설정
  demo_infos.json
  pcdet/               OpenPCDet + 미리 빌드한 CUDA 확장
video/live_demo.mp4    시연 영상
```

## 범위

- 검출에는 LiDAR 점군만 씁니다. 카메라 이미지는 보기 편하라고 같이 띄울 뿐입니다.
- 이 저장소는 추론과 평가 확인만 합니다. 학습 코드는 없습니다.
- `scoring.py`의 AP는 Waymo 공식 평가 도구가 아니라 LEVEL_1, IoU 0.7 기준을 직접 구현한 것입니다.
  화면 오른쪽 아래의 시험셋 전체 결과가 보고서 기준 수치입니다.

## 라이선스

직접 작성한 코드는 MIT입니다([`LICENSE`](LICENSE)). 함께 들어 있는 OpenPCDet은 Apache 2.0이고,
학습 가중치와 영상에는 Waymo Open Dataset 약관이 걸립니다.
자세한 내용은 [`THIRD_PARTY.md`](THIRD_PARTY.md)에 적어 두었습니다.
