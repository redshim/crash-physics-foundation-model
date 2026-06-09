import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralConv1d(nn.Module):
    """1D Fourier Layer 스켈레톤 (연속 장 해석용)"""
    def __init__(self, in_channels, out_channels, modes1):
        super(SpectralConv1d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, dtype=torch.cfloat))

    def forward(self, x):
        batchsize = x.shape[0]
        # FFT 적용
        x_ft = torch.fft.rfft(x)
        # 스펙트럼 공간에서의 필터링
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1] = torch.einsum("bix,iox->box", x_ft[:, :, :self.modes1], self.weights1)
        # 역 FFT
        x = torch.fft.irfft(out_ft, n=x.size(-1))
        return x

class NeuralOperator(nn.Module):
    """
    메쉬 해상도 불변성을 지닌 Neural Operator 스켈레톤
    거친 메쉬나 조밀한 메쉬 관계없이 동일한 역학 추론.
    """
    def __init__(self, modes=16, width=64):
        super(NeuralOperator, self).__init__()
        self.modes = modes
        self.width = width
        
        # 실제 환경에서는 Graph Neural Operator (GNO)의 커널 적분을 사용.
        # 본 PoC에서는 단순화된 1D FNO 레이어로 개념 증명
        self.fc0 = nn.Linear(128, self.width) # Hybrid model에서 넘어온 hidden_dim 가정
        
        self.conv0 = SpectralConv1d(self.width, self.width, self.modes)
        self.conv1 = SpectralConv1d(self.width, self.width, self.modes)
        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 64) # 최종 노드 특성 예측용 (예: 변위, 속도 등)

    def forward(self, x):
        # x shape: [batch, num_nodes, hidden_dim]
        # FNO 처리를 위해 transpose: [batch, hidden_dim, num_nodes]
        x = self.fc0(x).permute(0, 2, 1)
        
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = F.gelu(x1 + x2)
        
        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = F.gelu(x1 + x2)
        
        # 다시 원래 형태로 복구
        x = x.permute(0, 2, 1)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        return x
