"""This script is based on https://github.com/iantangc/ContrastiveLearningHAR"""
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from cba.har.utils.types import EncoderType


class SimCLRProjector(nn.Module):
    def __init__(self, embedding_dim, batch_size, device, encoder_type):
        super(SimCLRProjector, self).__init__()

        # 1D conv Encoder to get the outputs at each timestep
        # print("in init simclr head", embedding_dim)
        self.projection1 = nn.Linear(embedding_dim, 256)
        self.activation = nn.ReLU()
        self.projection2 = nn.Linear(256, 128)
        self.projection3 = nn.Linear(128, 50)
        self.embedding_dim = embedding_dim
        self.device = device
        self.batch_size = batch_size
        self.encoder_type = encoder_type

    def forward(self, encoding):
        # print("in forward of simclr head", encoding.shape)
        ## This only handling the case when the backbone encoder is a Conv

        if self.encoder_type == EncoderType.CONVOLUTION:
            encoding = F.max_pool1d(encoding, kernel_size=encoding.shape[2]).squeeze(2)
        elif self.encoder_type == EncoderType.RECURRENT:
            encoding = encoding[:, -1, :]
            encoding = encoding.contiguous().view(-1, self.embedding_dim)
        elif self.encoder_type == EncoderType.CONVRECURRENT:
            encoding = encoding[:, -1, :]
            encoding = encoding.contiguous().view(-1, self.embedding_dim)
        elif self.encoder_type == EncoderType.CPCENC:
            encoding = encoding[:, -1, :]
            encoding = encoding.contiguous().view(-1, self.embedding_dim)

        p1 = self.activation(self.projection1(encoding))
        p2 = self.activation(self.projection2(p1))
        p3 = self.projection3(p2)

        return p3

    def loss(self, out0, out1, temperature=0.1):
        """Cite: https://github.com/lightly-ai/lightly/blob/master/lightly/loss/ntx_ent_loss.py"""
        out0 = nn.functional.normalize(out0, dim=1)
        out1 = nn.functional.normalize(out1, dim=1)
        out0_large = out0
        out1_large = out1

        diag_mask = torch.eye(self.batch_size, device=out0.device, dtype=torch.bool)
        criterion = nn.CrossEntropyLoss(reduction="mean")

        # calculate similiarities
        # here n = batch_size and m = batch_size * world_size
        # the resulting vectors have shape (n, m)
        logits_00 = torch.einsum("nc,mc->nm", out0, out0_large) / temperature
        logits_01 = torch.einsum("nc,mc->nm", out0, out1_large) / temperature
        logits_10 = torch.einsum("nc,mc->nm", out1, out0_large) / temperature
        logits_11 = torch.einsum("nc,mc->nm", out1, out1_large) / temperature

        logits_00 = logits_00[~diag_mask].view(self.batch_size, -1)
        logits_11 = logits_11[~diag_mask].view(self.batch_size, -1)

        # concatenate logits
        # the logits tensor in the end has shape (2*n, 2*m-1)
        logits_0100 = torch.cat([logits_01, logits_00], dim=1)
        logits_1011 = torch.cat([logits_10, logits_11], dim=1)
        logits = torch.cat([logits_0100, logits_1011], dim=0)

        # create labels
        labels = torch.arange(self.batch_size, device=self.device, dtype=torch.long)
        # labels = labels + dist.rank() * self.batch_size
        labels = labels.repeat(2)

        loss = criterion(logits, labels)
        return loss
