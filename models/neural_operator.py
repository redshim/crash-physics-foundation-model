import torch
import torch.nn as nn

try:
    from modulus.models.fno import FNO # NVIDIA Modulus 내장 FNO 사용
except ImportError:
    # Dummy FNO for pure PyTorch debugging
    class FNO(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.linear = nn.Linear(kwargs.get('in_channels', 128), kwargs.get('out_channels', 64))
        def forward(self, x):
            x = x.permute(0, 2, 1)
            x = self.linear(x)
            return x.permute(0, 2, 1)

class NeuralOperator(nn.Module):
    """
    NVIDIA Modulus 기반 FNO (Fourier Neural Operator) 래퍼
    """
    def __init__(self, in_channels=128, out_channels=64):
        super(NeuralOperator, self).__init__()
        # Modulus의 1D FNO 인스턴스화
        self.fno = FNO(
            in_channels=in_channels,
            out_channels=out_channels,
            decoder_layers=2,
            decoder_layer_size=128,
            dimension=1,
            latent_channels=32,
            num_fno_layers=4,
            num_fno_modes=16,
            padding=9,
        )

    def forward(self, x):
        # x shape: [batch, num_nodes, hidden_dim] -> FNO의 경우 채널이 앞쪽
        # [batch, in_channels, num_nodes]
        x = x.permute(0, 2, 1)
        x = self.fno(x)
        # 다시 원래 형태로 복구 [batch, num_nodes, out_channels]
        x = x.permute(0, 2, 1)
        return x
