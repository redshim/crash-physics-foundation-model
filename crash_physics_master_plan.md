# 자동차 충돌해석 물리 파운데이션 모델 마스터 플랜

> [!NOTE]
> **작성자**: CAE & Physics-AI 융합 랩 수석 아키텍트
> **문서 목적**: 수 시간~수 일이 소요되는 기존 명시적 유한요소해석(Explicit FEA) 솔버를 대체/가속하기 위한 '충돌해석 특화 파운데이션 모델' 아키텍처 및 구현 로드맵 정의.

---

## 1. 데이터 파이프라인 및 멀티모달 표현 (Data Pipeline & Representation)

가장 큰 난제는 비정형 3D 메쉬 데이터와 이질적인 물리량(스칼라, 벡터, 텐서)을 AI가 학습할 수 있는 일관된 형태로 인코딩하는 것입니다.

### 1.1 데이터 통합 방법론
*   **CAE 및 시험 데이터의 융합**: 과거 LS-DYNA/PAM-CRASH의 `d3plot` 데이터와 실제 충돌장 시험(고속 카메라, 가속도 센서, 스트레인 게이지) 데이터를 병합합니다.
*   **Multi-modal Contrastive Learning**: 실제 고속 카메라 영상의 형상 변형(2D/3D 시계열)과 센서 가속도 그래프, 그리고 CAE의 3D 노드 변형량을 같은 Latent Space로 프로젝션하여 상호 교차 검증 및 정렬(Alignment)을 수행하는 파이프라인을 구축합니다.

### 1.2 기하학/물리량 인코딩 모델
*   **알고리즘**: **Hierarchical Mesh-based Graph Representation** 채택.
    *   차량 메쉬를 단순한 Point Cloud나 Voxel이 아닌 그래프(Graph) 구조로 인코딩합니다. 
    *   **Node**: 요소(Element)의 적분점 또는 절점. `[위치(x,y,z), 속도(v), 가속도(a), 질량(m), 응력/변형률 텐서]`를 Feature로 갖습니다.
    *   **Edge**: 노드 간의 물리적 연결성. `[거리, 요소 타입(Shell, Solid), 재료 특성(밀도, 영률, 항복응력 등 비선형 물성 곡선 임베딩)]`을 Feature로 갖습니다.
*   **Breakthrough (한계 돌파)**: 1천만 개 노드를 연산하는 것은 O(N^2) 메모리 병목을 유발합니다. 따라서 부품 단위 -> 서브 어셈블리 -> 전체 차량으로 이어지는 **Multi-scale Graph Pooling** 계층을 도입하여 거시적 변형 파동과 미시적 파단을 동시에 처리합니다.

---

## 2. 물리 인지 기반 모델 아키텍처 (Physics-Informed Architecture)

단순한 데이터 주도(Data-driven) 모델은 새로운 차종이나 해상도가 다른 메쉬에서 일반화되지 못합니다. 이를 해결하기 위해 기하학적 특성을 포착하는 Transformer와 해상도 불변성을 지닌 Neural Operator의 하이브리드 구조를 채택합니다.

### 2.1 하이브리드 네트워크 설계 (GeoTransolver + Neural Operator)
복잡한 차체 형상과 비선형 대변형(Large Deformation)을 모사하기 위해, 최신 기하 역학 AI 모델들의 앙상블을 설계합니다.
*   **전역 기하학/물리 상호작용 (GeoTransolver)**: 부품 간의 전역적인 상호작용과 대변형 거동은 **Geometric Transformer Solver (GeoTransolver)**를 활용합니다.
    *   *Self-Attention 기반 응력 전달*: 거대한 차체 내부에서 발생하는 충돌 응력파의 전달 경로를 Attention 메커니즘으로 학습하여, 충격 흡수부에서 섀시나 루프로 이어지는 복잡한 에너지 전달 과정을 빠르고 정확하게 포착합니다.
    *   *기하학적 불변성(Equivariance)*: 3D 기하학적 특징과 SE(3) Equivariance를 내재화하여, 차체의 기하학적 형태 변화와 회전/이동에 대해 물리 법칙의 일관성을 강력하게 유지합니다.
*   **연속적 물리장 및 메쉬 불변성 (Neural Operator)**: 차량마다 다른 메쉬 밀도(Mesh Resolution) 문제를 해결하고 연속적인 장(Field)을 해석하기 위해 **Neural Operator (예: GNO, FNO)**를 결합합니다.
    *   *해상도 불변성(Resolution-Invariance)*: 함수 공간(Function Space) 간의 매핑을 학습하므로, 5백만 개 노드의 조밀한 메쉬 모델이나 50만 개 노드의 거친 메쉬 모델에 관계없이 동일한 물리 역학 추론이 가능합니다.
    *   *동적 접촉 및 파단(Contact & Rupture)*: Neural Operator의 적분 커널(Integral Kernel) 및 반경 이웃 탐색 메커니즘을 동적으로 조정하여, 충돌 시 거리가 가까워지는 부품 간의 물리적 접촉이나 파단 임계치를 넘는 찢어짐을 연속장(Continuous Field) 내에서 스무스하게 캡처합니다.

### 2.2 물리적 제약조건 임베딩 (Physics-Informed Loss)
네트워크가 도출한 예측값 $\hat{y}$ 가 뉴턴 역학을 따르도록 Physics-Informed Loss(PINN)를 적용합니다.

> **개념적 수식**: $L_{total} = L_{data} + \lambda_1 L_{momentum} + \lambda_2 L_{energy} + \lambda_3 L_{contact\_penalty}$

*   **$L_{momentum}$ (운동량 보존)**: 내부 응력 발산과 외부 힘의 합이 관성력(질량×가속도)과 일치하지 않으면 패널티를 부여. $\Vert \rho \frac{\partial v}{\partial t} - \nabla \cdot \sigma - f_{ext} \Vert^2_2$
*   **$L_{energy}$ (에너지 보존)**: 소모된 소성 변형 에너지의 총합이 초기 운동 에너지의 감소량과 일치하는지 강제합니다.

---

## 3. 학습 모델링 및 파인튜닝 (Training Strategy)

### 3.1 사전 학습 (Pre-training via SSL)
수천 대의 기존 차량 충돌 시뮬레이션 데이터를 활용한 **Self-Supervised Learning**.
*   **Masked Material Prediction (MMP)**: 일부 부품의 두께나 재료 속성을 마스킹하고, 변형 궤적만을 보고 원래의 물성을 역으로 예측하는 Task. 이를 통해 모델이 "물성과 변형 간의 물리적 상관관계"를 내재화합니다.
*   **Next-Step Dynamics Prediction**: 시점 $t_0, t_1$의 상태를 입력받아 $t_2, t_3 ... t_{10}$ 까지의 궤적을 롤아웃(Rollout) 방식으로 자율 예측 학습합니다.

### 3.2 제로/퓨샷 추론 (Zero/Few-Shot Generalization)
*   새로운 차체 뼈대나 새로운 전기차 플랫폼이 입력되었을 때, 메타 러닝(Meta-Learning) 기반의 **Conditioning**을 활용합니다.
*   **Breakthrough**: 전기차 배터리 팩 내부와 같이 완전히 새로운 도메인의 경우 Zero-shot은 위험합니다. 모델은 전체 차체 단위에서는 Zero-shot으로 거동을 예측하되, 매우 특이한 신규 부품은 기존 솔버(FEA)로 1~2 스텝만 해석하여 이를 파운데이션 모델에 Few-shot 힌트로 제공하는 **Solver-in-the-loop** 방식을 채택합니다.

---

## 4. 신뢰성 검증 및 해석 불확실성 통제 (Validation & Uncertainty)

엔지니어는 AI가 100% 맞다고 믿지 않습니다. 모델의 한계를 투명하게 공개하는 것이 중요합니다.

### 4.1 할루시네이션(Hallucination) 방지
*   **Physics-Constraint Projection**: 딥러닝 디코더가 예측한 노드 좌표가 물리적으로 불가능한 '음수 체적(Negative Volume, 요소가 뒤집히는 현상)'을 유발할 경우, 후처리(Projection Layer)를 통해 운동학적으로 유효한 경계 내로 위치를 강제 맵핑(Clipping)합니다.

### 4.2 정량적 평가 및 신뢰 구간(Uncertainty) 제시
*   **평가 지표 (Metrics)**: 노드 변위 RMSE 뿐만 아니라, 엔지니어링 관점에서 중요한 **차체 침입량(Intrusion), 에너지 흡수 곡선 편차, 최고 가속도(G) 및 HIC(탑승자 두부 상해 기준)**를 최종 정량 지표로 사용합니다.
*   **불확실성 시각화 (Deep Ensembles / MC Dropout)**: 예측된 변형 차량 모델을 CAE 뷰어에 띄울 때, AI가 자신의 예측에 확신이 없는 영역(Uncertainty > Threshold)을 붉은색 히트맵으로 강조합니다. 
*   **엔지니어링 Action 제안**: *"전면 범퍼 및 크래시 박스 거동 예측 신뢰도 98%. 단, A필러 접합부 부근의 파단 예측 신뢰도 65% (붉은색 표기). 해당 부위 중심으로 국부적 명시적 FEA 해석 권장."* 과 같은 AI 어드바이저 시스템을 구현합니다.

---
> [!IMPORTANT]
> 본 마스터 플랜의 1차 마일스톤은 전체 차량 모델 적용 전, 비선형성이 가장 극심한 'B-pillar 동적 측면 굽힘 및 크래시 박스 압축(Axial Crush)' 단품 데이터셋을 대상으로 3개월 내에 PoC를 완료하는 것입니다.
