import torch
import torch.nn as nn
from .geotransolver import GeoTransolver
from .neural_operator import NeuralOperator

class HybridCrashModel(nn.Module):
    """
    GeoTransolver와 Neural Operator의 앙상블 (하이브리드 파운데이션 모델)
    """
    def __init__(self, node_dim=10, edge_dim=5, output_dim=3):
        """
        node_dim: (위치 x,y,z, 속도 vx,vy,vz, 가속도, 질량, 물성 등)
        edge_dim: (거리, 요소 타입 등)
        output_dim: (예상되는 다음 시점의 가속도/속도 또는 변위 3D 벡터)
        """
        super(HybridCrashModel, self).__init__()
        hidden_dim = 128
        
        # 1. 기하학적 전역 상호작용 포착 모듈
        self.geo_solver = GeoTransolver(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim)
        
        # 2. 해상도 불변 연속장 해석 모듈
        # geo_solver 의 출력(hidden_dim)을 받아서 처리
        self.neural_operator = NeuralOperator(modes=16, width=64)
        
        # 최종 프로젝션 레이어
        self.output_head = nn.Linear(64, output_dim)

    def forward(self, nodes, edges=None):
        """
        Forward Pass
        """
        # Step 1: 기하학 기반 어텐션으로 응력파 파악
        geo_features = self.geo_solver(nodes, edges)
        
        # Step 2: Neural Operator로 연속 장 모델링 및 해상도 불변 처리
        operator_features = self.neural_operator(geo_features)
        
        # Step 3: 최종 상태 예측 (예: 가속도, 변위 등)
        pred = self.output_head(operator_features)
        
        return pred
