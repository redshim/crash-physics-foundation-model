import torch
import torch.optim as optim
import numpy as np

try:
    import hydra
    from omegaconf import DictConfig
    from modulus.sym.solver import Solver
    from modulus.sym.domain import Domain
    from modulus.sym.domain.constraint import PointwiseConstraint
    from modulus.sym.dataset import DictDataset
    MODULUS_AVAILABLE = True
except ImportError:
    MODULUS_AVAILABLE = False
    print("[경고] NVIDIA Modulus가 설치되지 않았습니다. 순수 PyTorch 기반 디버그 모드로 실행합니다.")

from models.hybrid_model import HybridCrashModel

def run_debug_mode():
    """
    Modulus 환경 없이 모델의 텐서 플로우를 검증하는 디버그 루프입니다.
    - 목적: NVIDIA 의존성이 없는 로컬 환경에서도 모델 구조(GeoTransolver + FNO)의 Forward/Backward 에러 여부를 점검합니다.
    - 데이터: 100개의 노드를 가진 가상 차량 충돌 그래프 데이터 텐서를 자체 생성합니다.
    """
    print("--- 🛠️ PyTorch 디버그 학습 루프 시작 ---")
    
    # 1. 모델 인스턴스화
    model = HybridCrashModel(node_dim=10, edge_dim=5, output_dim=3)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    mse_loss = torch.nn.MSELoss()
    
    # 2. 더미 데이터 생성
    batch_size, num_nodes = 2, 100
    dummy_in_vars = {
        "nodes": torch.randn(batch_size, num_nodes, 10),
        "edges": torch.randn(batch_size, num_nodes, 5)
    }
    dummy_targets = torch.randn(batch_size, num_nodes, 3) # 타겟 가속도
    
    # 3. Forward 및 Backward Pass 검증
    for epoch in range(3):
        optimizer.zero_grad()
        out_vars = model(dummy_in_vars)
        pred = out_vars["pred_acceleration"]
        
        loss = mse_loss(pred, dummy_targets)
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch+1}/3 | Debug Loss: {loss.item():.4f} | Tensor Shape Match OK!")

if MODULUS_AVAILABLE:
    from utils.physics_loss import CrashPhysicsEquation
    
    @hydra.main(version_base="1.2", config_path="conf", config_name="config")
    def main(cfg: DictConfig):
        """
        NVIDIA Modulus 공식 학습 파이프라인.
        - Hydra 설정 파일을 통해 분산학습(Multi-GPU)과 하이퍼파라미터를 자동 제어합니다.
        - 모델과 PDE(물리 제약식)를 Domain Constraint로 매핑하여 Solver가 학습을 수행합니다.
        """
        print("--- 🚗 NVIDIA Modulus 기반 충돌해석 모델 학습 초기화 ---")

        hybrid_model = HybridCrashModel(node_dim=10, edge_dim=5, output_dim=3)
        crash_eq = CrashPhysicsEquation(rho=7850.0) 
        
        domain = Domain()
        
        # 더미 데이터 생성 (배치 128, 노드 100개 기준)
        batch_size = cfg.batch_size.train
        num_nodes = 100
        
        invar = {
            "nodes": np.random.randn(batch_size, num_nodes, 10).astype(np.float32),
            "edges": np.random.randn(batch_size, num_nodes, 5).astype(np.float32)
        }
        
        outvar = {
            "pred_acceleration": np.random.randn(batch_size, num_nodes, 3).astype(np.float32),
            "momentum_x": np.zeros((batch_size, num_nodes, 1), dtype=np.float32),
            "momentum_y": np.zeros((batch_size, num_nodes, 1), dtype=np.float32),
            "momentum_z": np.zeros((batch_size, num_nodes, 1), dtype=np.float32),
            "energy_conservation": np.zeros((batch_size, num_nodes, 1), dtype=np.float32),
        }

        dataset = DictDataset(invar=invar, outvar=outvar)
        
        constraint = PointwiseConstraint.from_dataset(
            nodes=[hybrid_model.make_node(name="hybrid_network")] + crash_eq.make_nodes(),
            dataset=dataset,
            batch_size=batch_size
        )
        domain.add_constraint(constraint, "dummy_crash_constraint")
        
        solver = Solver(cfg, domain)
        print("--- Solver 설정 완료. ---")
        # solver.solve() # 실제 구동 시뮬레이션용
        print("가상 시뮬레이션 환경 구축 성공!")

    if __name__ == "__main__":
        main()
else:
    if __name__ == "__main__":
        run_debug_mode()
