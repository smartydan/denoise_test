import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba import ModelArgs, Mamba


class FFN(nn.Module):
    def __init__(self, d_model, bidirectional=True, dropout=0):
        super().__init__()
        self.gru = nn.GRU(d_model, d_model * 2, 1, bidirectional=bidirectional)
        self.linear = (
            nn.Linear(d_model * 2 * 2, d_model)
            if bidirectional
            else nn.Linear(d_model * 2, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x, _ = self.gru(x)
        x = F.leaky_relu(x)
        x = self.dropout(x)
        x = self.linear(x)

        return x


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, bidirectional=True, dropout=0):
        super(TransformerBlock, self).__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, bidirectional=bidirectional)
        self.dropout2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        xt = self.norm1(x)
        xt, _ = self.attention(
            xt, xt, xt, attn_mask=attn_mask, key_padding_mask=key_padding_mask
        )
        x = x + self.dropout1(xt)

        xt = self.norm2(x)
        xt = self.ffn(xt)
        x = x + self.dropout2(xt)

        x = self.norm3(x)

        return x


class TSTransformerBlock(nn.Module):
    def __init__(self, dense_channel, n_heads=4, bidirectional=True, dropout=0):
        super().__init__()
        self.time_transformer = TransformerBlock(
            d_model=dense_channel,
            n_heads=n_heads,
            bidirectional=bidirectional,
            dropout=dropout,
        )
        self.freq_transformer = TransformerBlock(
            d_model=dense_channel,
            n_heads=n_heads,
            bidirectional=bidirectional,
            dropout=dropout,
        )

    def forward(self, x):
        b, c, t, f = x.size()
        x = x.permute(0, 3, 2, 1).contiguous().view(b * f, t, c)
        x = self.time_transformer(x) + x
        x = x.view(b, f, t, c).permute(0, 2, 1, 3).contiguous().view(b * t, f, c)
        x = self.freq_transformer(x) + x
        x = x.view(b, t, f, c).permute(0, 3, 1, 2)
        return x


class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class SimpleDenseBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size=(3, 3), depth=2, use_se=True
    ):
        super().__init__()
        self.depth = depth
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        in_channels if layer == 0 else out_channels,
                        out_channels,
                        kernel_size,
                        padding=(1, 1),
                    ),
                    nn.InstanceNorm2d(out_channels, affine=True),
                    nn.PReLU(out_channels),
                )
                for layer in range(depth)
            ]
        )
        self.se = SEBlock(out_channels) if use_se else nn.Identity()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.se(x)
        return x


class DenoiseModel(nn.Module):
    def __init__(
        self,
        num_hidden=4,
        input_channels=2,
        hidden_dim=64,
        output_channels=1,
        use_mamba=False,
    ):
        super().__init__()
        self.encoder1 = SimpleDenseBlock(
            input_channels, hidden_dim, depth=2, use_se=True
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=(1, 3),
                stride=(1, 2),
                padding=(0, 1),
            ),
            nn.InstanceNorm2d(hidden_dim, affine=True),
            nn.PReLU(hidden_dim),
        )
        self.encoder2 = SimpleDenseBlock(
            hidden_dim, hidden_dim * 2, depth=2, use_se=True
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(
                hidden_dim * 2,
                hidden_dim * 2,
                kernel_size=(1, 3),
                stride=(1, 2),
                padding=(0, 1),
            ),
            nn.InstanceNorm2d(hidden_dim * 2, affine=True),
            nn.PReLU(hidden_dim * 2),
        )
        self.hidden = (
            Mamba(
                ModelArgs(
                    d_model=hidden_dim * 2,
                    n_layer=num_hidden,
                    expand=2,
                )
            )
            if use_mamba
            else nn.ModuleList(
                [TSTransformerBlock(hidden_dim * 2) for _ in range(num_hidden)]
            )
        )
        self.up1_mag = nn.ConvTranspose2d(
            hidden_dim * 2,
            hidden_dim,
            kernel_size=(1, 3),
            stride=(1, 2),
            padding=(0, 1),
            output_padding=(0, 0),
        )
        self.up1_mag_prelu = nn.PReLU(hidden_dim)
        self.decoder1_mag = SimpleDenseBlock(
            hidden_dim * 3, hidden_dim, depth=2, use_se=True
        )
        self.up2_mag = nn.ConvTranspose2d(
            hidden_dim,
            hidden_dim,
            kernel_size=(1, 3),
            stride=(1, 2),
            padding=(0, 1),
            output_padding=(0, 0),
        )
        self.up2_mag_prelu = nn.PReLU(hidden_dim)
        self.decoder2_mag = SimpleDenseBlock(
            hidden_dim * 2, hidden_dim, depth=2, use_se=True
        )
        self.mask_head = nn.Conv2d(hidden_dim, output_channels, kernel_size=1)
        self.up1_pha = nn.ConvTranspose2d(
            hidden_dim * 2,
            hidden_dim,
            kernel_size=(1, 3),
            stride=(1, 2),
            padding=(0, 1),
            output_padding=(0, 0),
        )
        self.up1_pha_prelu = nn.PReLU(hidden_dim)
        self.decoder1_pha = SimpleDenseBlock(
            hidden_dim * 3, hidden_dim, depth=2, use_se=True
        )
        self.up2_pha = nn.ConvTranspose2d(
            hidden_dim,
            hidden_dim,
            kernel_size=(1, 3),
            stride=(1, 2),
            padding=(0, 1),
            output_padding=(0, 0),
        )
        self.up2_pha_prelu = nn.PReLU(hidden_dim)
        self.decoder2_pha = SimpleDenseBlock(
            hidden_dim * 2, hidden_dim, depth=2, use_se=True
        )
        self.phase_head = nn.Conv2d(hidden_dim, output_channels, kernel_size=1)

    def forward(self, noisy_amp, noisy_pha):
        x = torch.stack([noisy_amp, noisy_pha], dim=1).permute(0, 1, 3, 2)

        e1 = self.encoder1(x)
        x = self.down1(e1)
        e2 = self.encoder2(x)
        x = self.down2(e2)

        x_mag = self.up1_mag(x)
        x_mag = self.up1_mag_prelu(x_mag)
        x_mag = torch.cat([x_mag, e2], dim=1)
        x_mag = self.decoder1_mag(x_mag)
        x_mag = self.up2_mag(x_mag)
        x_mag = self.up2_mag_prelu(x_mag)
        x_mag = torch.cat([x_mag, e1], dim=1)
        x_mag = self.decoder2_mag(x_mag)
        mask = torch.sigmoid(self.mask_head(x_mag).squeeze(1).permute(0, 2, 1))

        x_pha = self.up1_pha(x)
        x_pha = self.up1_pha_prelu(x_pha)
        x_pha = torch.cat([x_pha, e2], dim=1)
        x_pha = self.decoder1_pha(x_pha)
        x_pha = self.up2_pha(x_pha)
        x_pha = self.up2_pha_prelu(x_pha)
        x_pha = torch.cat([x_pha, e1], dim=1)
        x_pha = self.decoder2_pha(x_pha)
        phase = torch.tanh(self.phase_head(x_pha).squeeze(1).permute(0, 2, 1))

        pred_mag = noisy_amp * mask
        pred_phase = noisy_pha + phase

        return pred_mag, pred_phase
