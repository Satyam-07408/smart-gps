import torch.nn as nn

class PathTransformer(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=8,
            num_encoder_layers=4,
            num_decoder_layers=4,
            batch_first=True
        )
        self.out = nn.Linear(d_model, 2)

    def forward(self, context, tgt):
        x = self.transformer(context, tgt)
        return self.out(x)
