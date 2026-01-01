import os
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.smartgps_dataset import SmartGPSDataset
from models.smartgps import SmartGPS
from utils import SimpleTokenizer

DATA_ROOT = "../data/assignment_dataset"

def path_loss(pred, gt, lengths):
    loss = 0
    for i, l in enumerate(lengths):
        loss += ((pred[i, :l] - gt[i, :l]) ** 2).mean()
    return loss / len(lengths)

def main():
    # -------- Build tokenizer from ALL annotation files --------
    tokenizer = SimpleTokenizer()

    ann_dir = os.path.join(DATA_ROOT, "annotations")
    texts = []

    for fname in os.listdir(ann_dir):
        if fname.endswith(".json"):
            with open(os.path.join(ann_dir, fname)) as f:
                ann = json.load(f)
                texts.append(ann["text"])

    tokenizer.build_vocab(texts)

    # -------- Dataset & Loader --------
    dataset = SmartGPSDataset(DATA_ROOT, tokenizer)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    # -------- Model --------
    model = SmartGPS(len(tokenizer.word2idx))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # -------- Training Loop --------
    for epoch in range(20):
        total_loss = 0.0

        for img, txt, path, plen in tqdm(loader, desc=f"Epoch {epoch}"):
            optimizer.zero_grad()
            pred = model(img, txt, path)
            loss = path_loss(pred, path, plen)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch} | Loss {avg_loss:.4f}")

        # ✅ SAVE AFTER EVERY EPOCH
        torch.save(model.state_dict(), "smartgps.pth")
        print("✅ Checkpoint saved: smartgps.pth")

    print("🎉 Training complete!")

if __name__ == "__main__":
    main()
