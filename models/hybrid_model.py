import torch
import torch.nn as nn
from .geotransolver import GeoTransolver
from .neural_operator import NeuralOperator

try:
    from modulus.models.meta import ModelMetaData
    from modulus.models.module import Module
except ImportError:
    class ModelMetaData:
        pass
    class Module(nn.Module):
        def __init__(self, meta=None):
            super().__init__()

class HybridCrashModel(Module):
    """
    GeoTransolver와 NVIDIA Modulus FNO의 앙상블 파운데이션 모델
    """
    def __init__(self, node_dim=10, edge_dim=5, output_dim=3):
        super(HybridCrashModel, self).__init__(meta=ModelMetaData())
        hidden_dim = 128
        
        self.geo_solver = GeoTransolver(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim)
        
        # Modulus 기반 Neural Operator
        self.neural_operator = NeuralOperator(in_channels=hidden_dim, out_channels=64)
        
        self.output_head = nn.Linear(64, output_dim)

    def forward(self, in_vars):
        """
        in_vars: Modulus 호환 입력 딕셔너리
        """
        nodes = in_vars.get("nodes")
        edges = in_vars.get("edges", None)
        
        if nodes is None:
            raise ValueError("Input 'nodes' is missing in in_vars")
            
        geo_features = self.geo_solver(nodes, edges)
        operator_features = self.neural_operator(geo_features)
        pred = self.output_head(operator_features)
        
        # Modulus는 출력 역시 딕셔너리 형태를 권장
        return {"pred_acceleration": pred}
