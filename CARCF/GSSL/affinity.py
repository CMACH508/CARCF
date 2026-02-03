import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.parameter import Parameter
import math

class Affinity(nn.Module):
    def __init__(self, d) -> None:
        super(Affinity, self).__init__()
        self.d = d
        self.A = Parameter(Tensor(self.d, self.d))
        self.reset_parameters()
    
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.d)
        self.A.data.uniform_(-stdv, stdv) #用从连续均匀分布中采样的数字填充自张量。
        self.A.data += torch.eye(self.d)

    def forward(self, X, Y):
        assert X.shape[1] == Y.shape[1] == self.d
        M = X @ self.A
        M = M @ Y.t()
        return M
