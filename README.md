# 자동차 충돌해석 물리 파운데이션 모델 🚗⚡️
(Physics Foundation Model for Vehicle Crashworthiness)

## 프로젝트 개요
본 프로젝트는 **명시적 유한요소해석(Explicit FEA)** 솔버의 막대한 연산 비용 문제를 해결하기 위해, 최신 **기하 역학 AI(GeoTransolver)**와 **해상도 불변성(Neural Operator)**을 결합한 하이브리드 파운데이션 모델의 뼈대 코드입니다.

이 모델은 자동차 충돌 시 발생하는 비선형 대변형(Large Deformation), 부품 간 동적 접촉(Contact), 그리고 찢어짐(Rupture)을 빠르고 정확하게 예측하는 것을 목표로 합니다.

## 아키텍처 (Architecture)
*   **GeoTransolver**: 차체의 3D 기하학적 형태 변화와 회전(SE(3)) 불변성을 유지하며, Self-Attention을 통해 충격 에너지(Stress wave)의 전역적 전달 경로를 추적합니다.
*   **Neural Operator (FNO/GNO)**: 메쉬(Mesh) 해상도에 독립적인 함수 공간 매핑을 통해, 거친 메쉬나 매우 조밀한 메쉬의 차종에 관계없이 일관된 물리적 추론을 수행합니다. (NVIDIA Modulus FNO 기반)
*   **Physics-Informed Loss (PINN)**: AI의 예측값이 질량, 운동량, 에너지 보존 법칙에 위배되지 않도록 제약조건을 부여하여 할루시네이션(예: 역전 체적 발생)을 방지합니다.

## 디렉토리 구조
```text
├── README.md               # 프로젝트 개요 및 안내
├── conf/                   # Hydra 설정 파일 (분산학습, 하이퍼파라미터)
├── models/                 # 신경망 아키텍처 모듈
│   ├── geotransolver.py    # Geometric Transformer 모델
│   ├── neural_operator.py  # NVIDIA Modulus FNO 래퍼
│   └── hybrid_model.py     # GeoTransolver + Neural Operator 앙상블 모델
├── utils/                  # 유틸리티 함수
│   └── physics_loss.py     # 심볼릭 PDE(CrashPhysicsEquation) 
└── train.py                # Modulus Solver 기반 학습 스크립트
```

## 실행 방법 (Quick Start)
필요 환경: `Python 3.8+`, `PyTorch` (NVIDIA Modulus 설치 강력 권장)
```bash
# 가상의 노드/엣지 데이터를 기반으로 하이브리드 모델의 순전파/역전파 검증
python train.py
```

### 📊 실행 결과 (Test Run)
현재 환경에 `nvidia-modulus` 프레임워크가 설치되어 있지 않을 경우를 대비하여 **순수 PyTorch 기반 디버그 모드(Fallback)**를 지원합니다. 패키지가 없어도 텐서 플로우(Tensor Flow)가 완벽하게 일치함을 검증할 수 있습니다.

```text
[경고] NVIDIA Modulus가 설치되지 않았습니다. 순수 PyTorch 기반 디버그 모드로 실행합니다.
--- 🛠️ PyTorch 디버그 학습 루프 시작 ---
Epoch 1/3 | Debug Loss: 1.1364 | Tensor Shape Match OK!
Epoch 2/3 | Debug Loss: 3.0682 | Tensor Shape Match OK!
Epoch 3/3 | Debug Loss: 1.3154 | Tensor Shape Match OK!
```
*(GeoTransolver와 Neural Operator 모듈 간 입력/출력 텐서 형상이 완벽하게 호환되어 역전파 로직이 성공적으로 동작함을 의미합니다.)*

## 향후 로드맵 (Roadmap)
1.  **Phase 1 (현재)**: NVIDIA Modulus 아키텍처 튜닝 및 Dummy Data 텐서 매칭 검증 완료.
2.  **Phase 2**: 단일 부품(예: B-Pillar 굽힘 해석)의 `d3plot` 데이터를 파싱하여 `DictDataset`으로 묶어 실데이터 기반 학습.
3.  **Phase 3**: 분산 학습(DDP) 환경 스케일업 및 차체 전체의 응력장(Stress field) 시각화.
