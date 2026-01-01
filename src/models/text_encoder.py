import torch.nn as nn

class TextEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding(x)
