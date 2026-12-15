"""LETS residual network: single-layer GRU, 96 hidden units."""

import torch.nn as nn


class LetsResidualGRU(nn.Module):
    def __init__(self, input_size: int = 28, hidden_size: int = 96, output_size: int = 7):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_size, output_size)

    def forward(self, window):
        out, _ = self.gru(window)
        return self.head(out[:, -1])
