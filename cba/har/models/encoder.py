
"""This script is based on https://github.com/harkash/on-the-role-of-features-in-har"""
"""This script is based on https://github.com/harkash/contrastive-predictive-coding-for-har"""
from torch import nn
from cba.har.utils.types import EncoderType
import numpy as np
import torch.nn.functional as F
import torch


class Encoder(nn.Module):
    def __init__(
        self,
        num_of_features: int,
        embedding_dim: int,
        encoder_type: EncoderType,
        additional_params: dict = {},
    ) -> None:
        super().__init__()

        if encoder_type == encoder_type.CONVOLUTION:
            self.model = ConvEncoder(num_of_features, embedding_dim)

        elif encoder_type == encoder_type.RECURRENT:
            self.model = LstmEncoder(num_of_features, embedding_dim)
        elif encoder_type == encoder_type.CONVRECURRENT:
            self.model = DeepConvLstmEncoder(num_of_features, embedding_dim)
        elif encoder_type == encoder_type.CPCENC:
            self.model = CPCEncoder(
                num_of_features,
                embedding_dim,
                additional_params["num_steps_prediction"],
            )

    def forward(self, inputs):
        return self.model(inputs)

    def predict_features(self, inputs):
        return self.model.predict_features(inputs)


class ConvEncoder(nn.Module):
    def __init__(
        self,
        num_of_features: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()
        # changing conv encoder according to Harish's best performing architecture
        stride = 1
        self.conv1 = nn.Conv1d(
            in_channels=num_of_features,
            out_channels=32,
            kernel_size=24,
            stride=stride,
        )
        self.conv2 = nn.Conv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=16,
            stride=stride,
        )
        self.conv3 = nn.Conv1d(
            in_channels=64,
            out_channels=embedding_dim,
            kernel_size=8,
            stride=stride,
        )

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.1)

        def _weights_init(m):
            if isinstance(m, (nn.Conv1d, nn.Linear, nn.Conv2d, nn.LSTM, nn.GRU)):
                nn.init.xavier_normal_(m.weight)
                m.bias.data.zero_()
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        self.apply(_weights_init)

    def forward(self, inputs):

        # input shape to conv1d is (N, C, L) N = Batch Size, C=Input channels, L= Length of Sequence
        # Multiple input channels dont imply adding another dims(does not make the network conv2d).
        # Mulitple channels mean different inputs in the same space. Like for images, we have Red, Green and Blue values for the same position
        # Similarly for signal data, we have 6 different values for the same time value

        inputs = inputs.permute(0, 2, 1)
        conv1_out = self.dropout(self.relu(self.conv1(inputs)))
        conv2_out = self.dropout(self.relu(self.conv2(conv1_out)))
        conv3_out = self.dropout(self.relu(self.conv3(conv2_out)))
        # conv3_out = conv3_out.permute(0, 2, 1)

        return conv3_out

    def predict_features(self, inputs):
        pass


class LstmEncoder(nn.Module):
    def __init__(
        self,
        num_of_features: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.rnn1 = nn.LSTM(
            input_size=num_of_features,
            hidden_size=embedding_dim,
            num_layers=2,
            batch_first=True,
        )

        def _weights_init(m):
            if isinstance(m, (nn.Conv1d, nn.Linear, nn.Conv2d, nn.LSTM, nn.GRU)):
                nn.init.xavier_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        self.apply(_weights_init)

    def forward(self, inputs):
        # input shape (N,L,H)   N=batch size L= seq len H = input size/ num_of_features

        rnn1_out, (hidden_n, cell_state) = self.rnn1(inputs)

        # output shape (N, L, Hout) Hout = hidden size

        return rnn1_out

    def predict_features(self, inputs):
        pass


class DeepConvLstmEncoder(nn.Module):
    def __init__(
        self,
        num_of_features: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(5, 1))
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(5, 1))

        self.conv3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(5, 1))

        self.conv4 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(5, 1))

        self.rnn1 = nn.LSTM(
            input_size=64 * num_of_features,
            hidden_size=embedding_dim,
            num_layers=2,
            bidirectional=False,
            batch_first=True,
            dropout=0.4,
        )

        def _weights_init(m):
            if isinstance(m, (nn.Conv1d, nn.Linear, nn.Conv2d)):
                nn.init.xavier_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        self.apply(_weights_init)

    def forward(self, inputs):

        inputs = torch.unsqueeze(inputs, dim=1)
        conv1_out = F.relu(self.conv1(inputs))
        conv2_out = F.relu(self.conv2(conv1_out))
        conv3_out = F.relu(self.conv3(conv2_out))
        conv4_out = F.relu(self.conv4(conv3_out))

        # print("conv4", conv_4.size())
        reshaped = conv4_out.permute(0, 2, 1, 3).contiguous()
        reshaped = reshaped.view(reshaped.shape[0], reshaped.shape[1], -1)

        rnn1_out, _ = self.rnn1(reshaped)

        return rnn1_out

    def predict_features(self, inputs):
        pass


class CPCEncoder(nn.Module):
    def __init__(
        self, num_of_features: int, embedding_dim: int, num_steps_prediction: int
    ) -> None:

        super().__init__()
        kernel_size = 3
        stride = 1
        padding = 1
        padding_mode = "reflect"

        self.conv1 = nn.Conv1d(
            in_channels=num_of_features,
            out_channels=32,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            padding_mode=padding_mode,
            bias=False,
        )
        self.conv2 = nn.Conv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            padding_mode=padding_mode,
            bias=False,
        )
        self.conv3 = nn.Conv1d(
            in_channels=64,
            out_channels=embedding_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            padding_mode=padding_mode,
            bias=False,
        )

        # RNN to obtain context vector
        self.rnn = nn.GRU(
            input_size=128,
            hidden_size=2 * embedding_dim,
            num_layers=2,
            bidirectional=False,
            batch_first=True,
            dropout=0.2,
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)
        self.num_steps_prediction = num_steps_prediction

        # def _weights_init(m):
        #     if isinstance(m, (nn.Conv1d, nn.Linear,nn.Conv2d , nn.LSTM, nn.GRU)):
        #         nn.init.xavier_normal_(m.weight)
        #     elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
        #         m.weight.data.fill_(1)
        #         m.bias.data.zero_()

        # self.apply(_weights_init)

    def forward(self, inputs):
        inputs_ = inputs.permute(0, 2, 1)
        inputs_ = self.dropout(self.relu(self.conv1(inputs_)))
        inputs_ = self.dropout(self.relu(self.conv2(inputs_)))
        inputs_ = self.dropout(self.relu(self.conv3(inputs_)))
        # print("output from conv", inputs_.shape)

        z = inputs_.permute(0, 2, 1)

        # print("input to rnn",z.shape)
        # Random timestep to start the future prediction from.
        # If the window is 50 timesteps and k=12, we pick a number from 0-37

        start = torch.randint(
            int(inputs.shape[1] - self.num_steps_prediction), size=(1,)
        ).long()

        # Need to pick the encoded data only until the starting timestep
        rnn_input = z[:, : start + 1, :]

        # Passing through the RNN
        r_out, (_) = self.rnn(rnn_input, None)

        return z, r_out, start

    def predict_features(self, inputs):
        inputs_ = inputs.permute(0, 2, 1)
        inputs_ = self.dropout(self.relu(self.conv1(inputs_)))
        inputs_ = self.dropout(self.relu(self.conv2(inputs_)))
        inputs_ = self.dropout(self.relu(self.conv3(inputs_)))
        z = inputs_.permute(0, 2, 1)

        # Passing through the RNN
        r_out, _ = self.rnn(z, None)

        return r_out
