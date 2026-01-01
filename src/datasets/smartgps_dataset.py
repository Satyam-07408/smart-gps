import os, json, torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

class SmartGPSDataset(Dataset):
    def __init__(self, root, tokenizer, max_path_len=50):
        self.root = root
        self.tokenizer = tokenizer
        self.max_path_len = max_path_len

        self.image_dir = os.path.join(root, "images")
        self.ann_dir = os.path.join(root, "annotations")

        self.keys = sorted([
            f.replace(".json", "")
            for f in os.listdir(self.ann_dir)
            if f.endswith(".json")
        ])

        self.transform = T.Compose([
            T.Resize((128, 128)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]

        # -------- Image --------
        img = Image.open(
            os.path.join(self.image_dir, f"{key}.png")
        ).convert("RGB")
        img = self.transform(img)

        # -------- Annotation --------
        with open(os.path.join(self.ann_dir, f"{key}.json")) as f:
            ann = json.load(f)

        # ✅ CORRECT text key
        command = ann["text"]

        text = torch.tensor(
            self.tokenizer.encode(command),
            dtype=torch.long
        )

        # -------- Path (will normalize later) --------
        path = torch.tensor(ann["path"], dtype=torch.float32)

        # -------- Normalize coordinates --------
        # Original images are 128x128 after resize
        path[:, 0] /= 128.0   # x
        path[:, 1] /= 128.0   # y

        length = min(len(path), self.max_path_len)

        padded = torch.zeros(self.max_path_len, 2)
        padded[:length] = path[:length]

        return img, text, padded, length
