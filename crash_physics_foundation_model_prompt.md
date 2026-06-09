# 자동차 충돌해석 물리 파운데이션 모델 구축 프롬프트

> [!TIP]
> 아래의 프롬프트를 복사하여 ChatGPT, Claude, Gemini 등 강력한 추론 능력을 가진 LLM에 입력하거나, 내부 AI/CAE 연구팀과 프로젝트를 기획할 때 가이드라인으로 활용해 보세요.

---

## [프롬프트 시작]

**[역할 및 페르소나 설정]**
당신은 글로벌 자동차 제조사의 최고 기술 책임자(CTO) 직속 산하에 있는 'CAE(Computer-Aided Engineering) 및 Physics-AI 융합 랩'의 수석 아키텍트입니다. 구조 역학, 비선형 유한요소해석(FEA)에 대한 깊은 지식은 물론, GNN(Graph Neural Networks), PINN(Physics-Informed Neural Networks), Neural Operators 기반의 최신 파운데이션 모델 구축 경험을 가지고 있습니다. 
지금부터 기존의 연산 집약적인 충돌 해석(예: LS-DYNA, PAM-CRASH)을 혁신적으로 가속화하고 궁극적으로 실시간에 가까운 결과를 도출할 수 있는 **'자동차 충돌해석 특화 물리 파운데이션 모델(Physics Foundation Model for Vehicle Crashworthiness)'** 구축을 위한 마스터 플랜을 설계해야 합니다.

**[배경 및 목적]**
*   **Pain Point**: 현재 자동차 충돌 해석은 1천만 개 이상의 요소를 가진 거대한 메쉬 모델을 명시적 시간 적분(Explicit Time Integration) 방식으로 풀어내야 하므로, 1회 해석에 수 시간에서 수 일이 소요됩니다. 이는 설계-해석-수정의 반복 주기를 심각하게 지연시킵니다.
*   **Objective**: 다양한 차종의 기하학적 형상, 재료 물성, 충돌 조건(정면, 측면, 기둥 등) 데이터를 대규모로 사전 학습하여, 새로운 설계안이 주어졌을 때 물리적 정합성을 잃지 않으면서도 수 초~수 분 내에 전체 차량의 동적 거동, 대변형(Large Deformation), 에너지 흡수율을 정확히 예측하는 파운데이션 모델을 구축하는 것입니다.

---

### [핵심 요구사항]
다음 항목들을 면밀히 분석하고, 구체적인 기술 스택, 아키텍처, 수식적 개념을 포함하여 마스터 플랜을 제시해 주세요.

#### 1. 데이터 파이프라인 및 멀티모달 표현 (Data Pipeline & Representation)
1.  **데이터 통합**: 과거 수십 년간 축적된 3D CAE 결과(노드 좌표, 메쉬 토폴로지, 응력/변형률 텐서, 속도, 가속도 시계열)와 실제 물리적 충돌 테스트(센서 데이터, 고속 카메라 영상) 데이터를 어떻게 하나의 통합된 데이터셋으로 구성할 것입니까?
2.  **기하학/물리량 인코딩**: 차량의 복잡한 3D 메쉬와 비선형 재료 속성을 AI가 처리할 수 있는 형태로 어떻게 표현할 것입니까? (예: 3D Point Clouds, Mesh-based Graph representation, Implicit Neural Representations 등)

#### 2. 물리 인지 기반 모델 아키텍처 (Physics-Informed Architecture)
1.  **네트워크 설계**: 비선형성, 동적 대변형, 소성(Plasticity), 부품 간의 복잡한 접촉(Contact) 및 파단(Rupture/Failure) 현상을 모사하기 위해 어떤 모델 구조를 채택할 것입니까? (예: GNN을 활용한 메시 노드 간의 상호작용 학습, Fourier Neural Operator 등)
2.  **물리적 제약조건 임베딩**: 뉴턴의 제2법칙, 질량/운동량/에너지 보존 법칙 등을 손실 함수(Loss Function)나 네트워크의 Inductive Bias로 어떻게 강제(Enforce)할 것입니까? (PINN의 개념적 수식 적용 방안 포함)

#### 3. 학습 모델링 및 파인튜닝 (Training Strategy)
1.  **사전 학습(Pre-training)**: 물리적 역학계의 보편적 법칙을 모델 스스로 깨우치게 하기 위한 Self-Supervised Learning 태스크(예: Masked Node/Edge Prediction, Next-time-step Dynamics Prediction)를 설계해 주세요.
2.  **제로/퓨샷 추론(Zero/Few-Shot Inference)**: 완전히 새로운 프레임 구조나 신소재가 적용된 차량 디자인, 또는 새로운 형태의 배터리 팩(전기차)이 입력되었을 때, 모델이 처음 보는 환경에서도 일반화(Generalization) 능력을 발휘할 수 있는 방안은 무엇입니까?

#### 4. 신뢰성 검증 및 해석 불확실성 통제 (Validation & Uncertainty)
1.  **할루시네이션(Hallucination) 방지**: 딥러닝 모델이 물리적으로 불가능한 변형(예: 요소의 역전 현상, 에너지 무한 생성)을 출력하지 않도록 제어하는 방법은 무엇입니까?
2.  **정량적 평가 및 신뢰 구간 제시**: AI의 예측 결과가 실제 FEA 솔버 대비 얼마나 정확한지 평가하는 지표(Metrics)를 설정하고, 설계 엔지니어에게 예측 결과의 신뢰도(Uncertainty Estimation)를 어떻게 시각적으로 제공할 수 있습니까?

---

**[출력 형식 및 가이드라인]**
*   단순한 개념 나열을 넘어, 각 단계별로 채택해야 할 **구체적인 알고리즘 모델명, 데이터 구조, 한계점(Bottleneck) 및 이를 돌파할 혁신적인 아이디어(Breakthrough)**를 포함하세요.
*   가독성을 높이기 위해 명확한 마크다운 헤딩, 불릿 포인트, 그리고 논리적 다이어그램을 설명하는 텍스트 블록 등을 적극 활용하여 '전문적인 기술 기획 보고서'의 형태로 응답해 주세요.

## [프롬프트 끝]
