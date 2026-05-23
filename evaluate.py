import torch
from torch.utils.data import DataLoader
from model.yolo_model import YOLOLike
from utils.dataset import YOLODataset

val_ds = YOLODataset("vehicle_dataset/valid/images","vehicle_dataset/valid/labels")
loader = DataLoader(val_ds,batch_size=8)

model = YOLOLike()
model.load_state_dict(torch.load("model.pth"))
model.eval()

correct,total = 0,0

with torch.no_grad():
    for imgs,targets in loader:
        preds = model(imgs)
        correct += ((preds[...,4]>0.5)==(targets[...,4]>0)).sum().item()
        total += targets[...,4].numel()

print("Accuracy:",correct/total)