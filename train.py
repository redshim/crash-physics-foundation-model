import torch
import torch.optim as optim
from models.hybrid_model import HybridCrashModel
from utils.physics_loss import PhysicsInformedLoss

def generate_dummy_data(batch_size=2, num_nodes=100, node_dim=10, edge_dim=5):
    """테스트용 가상 데이터 생성"""
    # [배치크기, 노드수, 피처수]
    nodes = torch.randn(batch_size, num_nodes, node_dim)
    # [배치크기, 엣지수, 엣지피처수] - PoC용으로 엣지수는 노드수와 같다고 임의 설정
    edges = torch.randn(batch_size, num_nodes, edge_dim)
    
    # 임의의 목표 가속도값 [배치크기, 노드수, 3(x,y,z)]
    targets = torch.randn(batch_size, num_nodes, 3)
    
    # 물리 법칙 계산용 (질량, 현재속도 등)
    mass = torch.rand(batch_size, num_nodes, 1) + 0.1
    current_vel = torch.randn(batch_size, num_nodes, 3)
    
    return nodes, edges, targets, mass, current_vel

def train():
    print("--- 🚗 자동차 충돌해석 물리 파운데이션 모델 학습 시작 ---")
    
    # 하이퍼파라미터
    batch_size = 2
    num_nodes = 500
    epochs = 5
    
    # 모델 초기화
    model = HybridCrashModel(node_dim=10, edge_dim=5, output_dim=3)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    pinn_loss_fn = PhysicsInformedLoss()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # 1. 데이터 로드 (Dummy)
        nodes, edges, targets, mass, current_vel = generate_dummy_data(batch_size, num_nodes)
        
        # 2. Forward Pass
        # 출력: 노드별 다음 스텝 예측 가속도/변위 [batch, num_nodes, 3]
        predictions = model(nodes, edges)
        
        # 예측된 속도 및 에너지 대략적 추정 (가상)
        pred_vel = current_vel + (predictions * 0.01) # dt = 0.01s 가정
        current_energy = 0.5 * mass * (current_vel**2)
        pred_energy = 0.5 * mass * (pred_vel**2)
        
        # 3. Physics-Informed Loss 계산
        total_loss, l_data, l_mom, l_eng = pinn_loss_fn.calculate_loss(
            predictions, targets, mass, current_vel, pred_vel, current_energy, pred_energy
        )
        
        # 4. Backward Pass & Optimize
        total_loss.backward()
        optimizer.step()
        
        print(f"Epoch [{epoch+1}/{epochs}] | Total Loss: {total_loss.item():.4f} | Data: {l_data.item():.4f} | Momentum: {l_mom.item():.4f} | Energy: {l_eng.item():.4f}")

if __name__ == "__main__":
    train()
