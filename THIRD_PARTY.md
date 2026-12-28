# 서드파티 구성요소

이 저장소는 실행에 필요한 외부 코드와 산출물을 함께 담고 있습니다. 각각의 출처와 조건은 아래와 같습니다.

## 1. OpenPCDet — `model/pcdet/`

| | |
|---|---|
| 출처 | <https://github.com/open-mmlab/OpenPCDet> |
| 저작권 | Copyright OpenPCDet Development Team (Shaoshuai Shi 외) |
| 라이선스 | Apache License 2.0 — 전문: [`model/pcdet/LICENSE`](model/pcdet/LICENSE) |
| 버전 | 0.6.0 (`model/pcdet/version.py`) |

`model/pcdet/` 아래 200여 개 파일은 OpenPCDet 패키지를 그대로 가져온 것입니다.
다른 PC에서 CUDA 확장을 다시 빌드하지 않고도 실시간 추론이 돌아가게 하려고, 소스와 함께
미리 빌드한 확장(`*.cp310-win_amd64.pyd`, Python 3.10 / Windows x64 / sm_75·86·89)을 포함했습니다.

이 데모를 위해 바꾼 부분은 세 군데입니다.

- `pcdet/datasets/waymonpz/waymonpz_dataset.py` — `.npz` 프레임을 직접 읽는 `WaymoNpzDataset`을 새로 넣었습니다.
- `pcdet/datasets/__init__.py` — 위 클래스를 `__all__`에 등록했습니다.
- `pcdet/config.py` — 설정 파일을 열 때 `encoding='utf-8'`을 지정했습니다. 한국어 Windows에서
  기본 인코딩(cp949)으로 열면 YAML 읽기가 실패합니다.

나머지 파일은 상류 코드와 동일합니다. Apache 2.0에 따라 원 저작권 표시와 라이선스 전문을
`model/pcdet/LICENSE`에 유지합니다.

### 인용

```bibtex
@misc{openpcdet2020,
    title  = {OpenPCDet: An Open-source Toolbox for 3D Object Detection from Point Clouds},
    author = {OpenPCDet Development Team},
    howpublished = {\url{https://github.com/open-mmlab/OpenPCDet}},
    year   = {2020}
}
```

## 2. Waymo Open Dataset — 데이터, 체크포인트, 영상

| | |
|---|---|
| 출처 | <https://waymo.com/open/> |
| 조건 | Waymo Dataset License Agreement for Non-Commercial Use |

- **`data/` (이 저장소에 없음)** — Waymo Open Dataset의 프레임·카메라 이미지·라벨에서 뽑아낸 것입니다.
  재배포가 허용되지 않아 저장소에 넣지 않았습니다. 직접 받아서 넣으셔야 합니다(README의 「data/ 준비」).
- **`model/best5.pth`** — Waymo Open Dataset으로 학습한 가중치입니다. 데이터셋 약관의 비상업적
  연구 목적 범위 안에서만 쓰실 수 있습니다.
- **`video/live_demo.mp4`** — 위 데이터로 앱을 돌리는 화면을 녹화한 것입니다.

데이터셋 약관은 Waymo가 정하며 이 저장소의 MIT 라이선스가 그 조건을 넓혀 주지 않습니다.

## 3. 런타임 의존성

`requirements.txt` / `requirements_gpu.txt`에 적힌 패키지(PyTorch, spconv, NumPy, OpenCV,
PyQt5, pyqtgraph 등)는 설치 시점에 각자의 라이선스로 PyPI에서 내려받습니다. 저장소에 포함되어
있지 않습니다.

## 4. 이 저장소에서 직접 작성한 부분

`demo_app.py`, `scoring.py`, `live_infer.py`, `tools/`, `run_demo.bat`, `setup_live_gpu.bat`,
`model/pvpp_demo.yaml`, `model/demo_infos.json` — MIT, [`LICENSE`](LICENSE) 참조.
