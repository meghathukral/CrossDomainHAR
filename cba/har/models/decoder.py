from torch import nn
from cba.har.utils.types import EncoderType


class Decoder(nn.Module):
    def __init__(
        self,
        num_of_features,
        embedding_dim,
        encoder_type: EncoderType,
        additional_params: dict,
    ) -> None:
        super().__init__()

        if encoder_type == encoder_type.CONVOLUTION:
            self.model = ConvDecoder(num_of_features, embedding_dim, additional_params)
        elif encoder_type == encoder_type.RECURRENT:
            self.model = LstmDecoder(num_of_features, embedding_dim, additional_params)

    def forward(self, inputs):
        return self.model(inputs)


class ConvDecoder(nn.Module):
    def __init__(self, num_of_features, embedding_dim, additional_params) -> None:
        super().__init__()

        kernel_size = additional_params["kernel_size"]
        stride = additional_params["stride"]
        padding = additional_params["padding"]
        padding_mode = additional_params["padding_mode"]

        latent_size = embedding_dim // 2
        self.embedding = nn.Sequential(nn.Linear(embedding_dim, latent_size), nn.ReLU())
        self.de_embedding = nn.Sequential(
            nn.Linear(latent_size, embedding_dim), nn.ReLU()
        )
        self.bn_1 = nn.BatchNorm1d(latent_size)
        self.bn_2 = nn.BatchNorm1d(embedding_dim)

        self.d_conv1 = nn.Sequential(
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=64,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                padding_mode=padding_mode,
                bias=False,
            ),
            nn.ReLU(),
        )
        self.d_conv2 = nn.Sequential(
            nn.Conv1d(
                in_channels=64,
                out_channels=32,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                padding_mode=padding_mode,
                bias=False,
            ),
            nn.ReLU(),
        )
        self.d_conv3 = nn.Sequential(
            nn.Conv1d(
                in_channels=32,
                out_channels=num_of_features,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                padding_mode=padding_mode,
                bias=False,
            ),
            nn.ReLU(),
        )

        def _weights_init(m):
            if isinstance(m, nn.Conv1d or nn.Linear):
                nn.init.xavier_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d or nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        self.apply(_weights_init)

    def forward(self, inputs):

        rep = inputs.view(-1, inputs.size()[1])

        embedding_out = self.embedding(rep)

        embedding = self.bn_1(embedding_out)

        de_embedding = self.bn_2(self.de_embedding(embedding))

        conv_back = de_embedding.view(inputs.shape)

        d_conv1_out = self.d_conv1(conv_back)

        d_conv2_out = self.d_conv2(d_conv1_out)

        d_conv3_out = self.d_conv3(d_conv2_out)

        out = d_conv3_out.transpose(1, 2)

        return out


class LstmDecoder(nn.Module):
    def __init__(self, num_of_features, embedding_dim, additional_params) -> None:
        super().__init__()
        self.seq_len = additional_params["seq_len"]
        self.num_of_features = num_of_features
        latent_size = embedding_dim // 2
        self.embedding = nn.Sequential(nn.Linear(embedding_dim, latent_size), nn.ReLU())
        self.de_embedding = nn.Sequential(
            nn.Linear(latent_size, embedding_dim), nn.ReLU()
        )
        self.bn_1 = nn.BatchNorm1d(latent_size)
        self.bn_2 = nn.BatchNorm1d(embedding_dim)

        self.hidden_dim = 2 * embedding_dim

        self.rnn1 = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=num_of_features,
            num_layers=2,
        )

        # self.output_layer = nn.Linear(self.hidden_dim, num_of_features)

    def forward(self, inputs):
        embedding_out = self.embedding(inputs)

        embedding = self.bn_1(embedding_out)

        de_embedding = self.bn_2(self.de_embedding(embedding))

        de_embedding = de_embedding[:, None, :]

        repeated_vector = de_embedding.repeat(1, self.seq_len, 1)

        rnn1_out, (hidden_n, cell_n) = self.rnn1(repeated_vector)

        return rnn1_out
