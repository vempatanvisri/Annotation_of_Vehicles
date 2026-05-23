import torch
import cv2
import numpy as np
from model.yolo_model import YOLOLike as YOLO

# class names (same order as training)
classes = ["car", "motorcycle", "bus", "truck"]

S = 7
C = 4
CONF_THRESHOLD = 0.3   # adjust if needed

# load model
model = YOLO(S=S, C=C)
model.load_state_dict(torch.load("model.pth", map_location=torch.device("cpu")))
model.eval()

# load image
img_path = "vehicle_dataset/valid/images/image_0000.jpg"
img = cv2.imread(img_path)

if img is None:
    print("❌ Image not found. Check path.")
    exit()

h, w, _ = img.shape

# preprocess
img_resized = cv2.resize(img, (224, 224)) / 255.0
img_tensor = torch.tensor(img_resized, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)

# prediction
with torch.no_grad():
    preds = model(img_tensor)[0]   # (S, S, 5+C)

print("Max confidence:", preds[..., 4].max().item())

# draw boxes
for i in range(S):
    for j in range(S):
        cell = preds[i, j]

        conf = cell[4].item()

        if conf > CONF_THRESHOLD:
            x, y, bw, bh = cell[0:4]

            # convert to pixel coords
            x = x.item() * w
            y = y.item() * h
            bw = bw.item() * w
            bh = bh.item() * h

            x1 = int(x - bw / 2)
            y1 = int(y - bh / 2)
            x2 = int(x + bw / 2)
            y2 = int(y + bh / 2)

            # clamp values (IMPORTANT)
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            # class
            class_probs = cell[5:]
            cls_id = torch.argmax(class_probs).item()
            label = classes[cls_id]

            # draw box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"{label} {conf:.2f}",
                (x1, max(y1 - 10, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

# show result
cv2.imshow("Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()