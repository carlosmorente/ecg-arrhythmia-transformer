import torch
import torch.nn as nn


class ECGArrhythmiaTransformer(nn.Module):
    """Hybrid 1D-CNN + Transformer Encoder for 12-lead ECG multi-label classification."""

    def __init__(self, in_channels: int = 12, num_classes: int = 5, d_model: int = 128, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.conv_stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            nn.Conv1d(64, d_model, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, leads=12, seq_len)
        features = self.conv_stem(x)              # (batch, d_model, reduced_len)
        seq = features.transpose(1, 2)            # (batch, reduced_len, d_model)
        encoded = self.transformer(seq)           # (batch, reduced_len, d_model)
        return self.classifier(encoded.transpose(1, 2))


if __name__ == "__main__":
    dummy_ecg = torch.randn(2, 12, 5000)  # 10s ECG at 500Hz
    model = ECGArrhythmiaTransformer()
    logits = model(dummy_ecg)
    print(f"Output logits shape: {logits.shape}")
