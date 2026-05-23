import torch
from torch.utils.data import DataLoader
from model.yolo_model import YOLOLike
from utils.dataset import YOLODataset
from utils.loss import YOLOLoss

train_ds = YOLODataset("vehicle_dataset/images/train","vehicle_dataset/labels/train")
val_ds = YOLODataset("vehicle_dataset/images/val","vehicle_dataset/labels/val")

train_loader = DataLoader(train_ds,batch_size=8,shuffle=True)
val_loader = DataLoader(val_ds,batch_size=8)

model = YOLOLike()
loss_fn = YOLOLoss()
opt = torch.optim.Adam(model.parameters(),lr=0.001)

for epoch in range(5):
    total_loss = 0
    for imgs,targets in train_loader:
        preds = model(imgs)
        loss = loss_fn(preds,targets)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss {total_loss:.4f}")

torch.save(model.state_dict(),"model.pth")