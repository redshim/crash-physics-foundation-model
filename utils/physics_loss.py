import torch

class PhysicsInformedLoss:
    """
    충돌 역학 기반 PINN 손실 함수
    """
    def __init__(self, lambda_data=1.0, lambda_momentum=0.1, lambda_energy=0.1):
        self.lambda_data = lambda_data
        self.lambda_momentum = lambda_momentum
        self.lambda_energy = lambda_energy
        self.mse_loss = torch.nn.MSELoss()

    def calculate_loss(self, pred, target, mass, current_vel, pred_vel, current_energy, pred_energy):
        """
        pred: 모델 예측값 (가속도 혹은 변위)
        target: 실제 라벨 (지도 학습의 경우)
        mass: 노드별 질량 텐서
        """
        # 1. Data-driven Loss (기본 라벨이 있을 경우)
        loss_data = self.mse_loss(pred, target)
        
        # 2. 운동량 보존 (Momentum Conservation) 가상 제약조건
        # m * a = F_internal + F_external 개념을 역산하여, 
        # 예측된 가속도로부터 도출된 동적 운동량이 이전 상태와 얼마나 물리적으로 부합하는지 체크 (PoC 레벨의 단순 수식화)
        # 실제 적용 시 응력(Stress) 텐서의 발산(Divergence) 항이 필요.
        predicted_momentum = mass * pred_vel
        loss_momentum = torch.mean((predicted_momentum - (mass * current_vel))**2)

        # 3. 에너지 보존 (Energy Conservation)
        # E_k(t) + E_p(t) = E_k(t+1) + E_p(t+1) + E_plastic_dissipation
        # 모델이 에너지 생성(Hallucination)을 하지 못하게 억제.
        loss_energy = torch.mean((pred_energy - current_energy)**2)
        
        # 4. Total Loss 결합
        total_loss = (self.lambda_data * loss_data) + \
                     (self.lambda_momentum * loss_momentum) + \
                     (self.lambda_energy * loss_energy)
                     
        return total_loss, loss_data, loss_momentum, loss_energy
