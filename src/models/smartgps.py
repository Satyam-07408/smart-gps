import torch
import torch.nn as nn
from .vision_encoder import VisionEncoder
from .text_encoder import TextEncoder
from .transformer import PathTransformer

class SmartGPS(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vision = VisionEncoder()
        self.text = TextEncoder(vocab_size)
        self.path_embed = nn.Linear(2, 256)
        self.transformer = PathTransformer()

    def forward(self, img, text, tgt_path):
        vision_tokens = self.vision(img)
        text_tokens = self.text(text)

        context = torch.cat([vision_tokens, text_tokens], dim=1)
        tgt = self.path_embed(tgt_path)

        return self.transformer(context, tgt)
