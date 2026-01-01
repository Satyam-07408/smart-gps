import os, json, torch
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as T

from models.smartgps import SmartGPS
from utils import SimpleTokenizer

TRAIN_ROOT = "../data/assignment_dataset"
TEST_ROOT = "../data/assignment_dataset/test_data"

def main():
    # -------- Build vocab from TRAIN --------
    ann_dir = f"{TRAIN_ROOT}/annotations"
    texts = []

    for f in os.listdir(ann_dir):
        if f.endswith(".json"):
            with open(os.path.join(ann_dir, f)) as jf:
                ann = json.load(jf)
                texts.append(ann["text"])   # ✅ correct key


    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(texts)

    # -------- Load model --------
    model = SmartGPS(len(tokenizer.word2idx))
    model.load_state_dict(torch.load("smartgps.pth", map_location="cpu"))
    model.eval()

    # -------- Pick one test sample --------
    test_ann_dir = f"{TEST_ROOT}/annotations"
    key = os.listdir(test_ann_dir)[0].replace(".json", "")

    with open(os.path.join(test_ann_dir, f"{key}.json")) as f:
        ann = json.load(f)

    command = ann["text"]

    img = Image.open(
        os.path.join(TEST_ROOT, "images", f"{key}.png")
    ).convert("RGB")

    tfm = T.Compose([T.Resize((128,128)), T.ToTensor()])
    img_t = tfm(img)

    text = torch.tensor(tokenizer.encode(command)).unsqueeze(0)
    tgt = torch.zeros(1, 50, 2)

    with torch.no_grad():
        pred = model(img_t.unsqueeze(0), text, tgt)

    path = pred.squeeze(0).numpy()

    # -------- Denormalize for plotting --------
    plt.figure(figsize=(5, 5))
    plt.imshow(img)

    plt.plot(
        path[:, 0],
        path[:, 1],
        'r-o',
        linewidth=2,
        markersize=4
    )

    # Force axes to image size
    plt.xlim(0, img.width)
    plt.ylim(img.height, 0)

    plt.title(command)
    plt.show()


if __name__ == "__main__":
    main()
