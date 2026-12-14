"""使用双向卷积 GRU 聚合周期内的匹配特征。"""

from __future__ import annotations

import torch
from torch import nn


class ConvGRUCell(nn.Module):
    """控制网格上的 GRU；不按时间截断隐状态。"""

    def __init__(self, input_channels, hidden_channels=64):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(input_channels + hidden_channels, 2 * hidden_channels, 3, padding=1)
        self.candidate = nn.Conv2d(input_channels + hidden_channels, hidden_channels, 3, padding=1)

    def forward(self, value, hidden):
        reset, update = self.gates(torch.cat((value, hidden), dim=1)).sigmoid().chunk(2, dim=1)
        candidate = self.candidate(torch.cat((value, reset * hidden), dim=1)).tanh()
        return (1 - update) * hidden + update * candidate


class BidirectionalTemporalHead(nn.Module):
    """全序列双向状态，零初始化残差使公共帧对网络的初始输出保持一致。"""

    def __init__(self, input_channels=132, hidden_channels=64):
        super().__init__()
        self.forward_cell = ConvGRUCell(input_channels, hidden_channels)
        self.backward_cell = ConvGRUCell(input_channels, hidden_channels)
        self.output = nn.Conv2d(2 * hidden_channels, 2, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, values):
        states = []
        for cell, indices in (
            (self.forward_cell, range(len(values))),
            (self.backward_cell, range(len(values) - 1, -1, -1)),
        ):
            hidden = values.new_zeros(1, cell.hidden_channels, *values.shape[-2:])
            result = []
            for t in indices:
                hidden = cell(values[t : t + 1], hidden)
                result.append(hidden)
            states.append(torch.cat(result if cell is self.forward_cell else result[::-1]))
        return self.output(torch.cat(states, dim=1)).float()
