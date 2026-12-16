from torch import nn
from typing import List


class Net(nn.Module):
    def __init__(self, list_of_modules: List) -> None:
        super().__init__()
        self.model = nn.Sequential(*list_of_modules)

    def forward(self, inputs):
        return self.model(inputs)
