import os
import cv2
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.segmentation import fcn_resnet50
from sklearn.metrics import precision_score, recall_score
import matplotlib.pyplot as plt
from PIL import Image

# Paths
base_dir = r"c:\Users\safee\Desktop\WORk\Sem-6\CV-Lab\Lab-8\archive (1)\VOC2012_train_val\VOC2012_train_val"
img_dir = os.path.join(base_dir, "JPEGImages")
mask_dir = os.path.join(base_dir, "SegmentationClass")

mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith('.png')])

# Smaller subsets for fast execution
train_files = mask_files[:100]
val_files = mask_files[100:115]

class VOCDataset(Dataset):
    def __init__(self, file_list, img_dim=(256, 256)):
        self.file_list = file_list
        self.img_dim = img_dim
        self.preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        f = self.file_list[idx]
        img_id = f.replace('.png', '')
        img_path = os.path.join(img_dir, img_id + '.jpg')
        mask_path = os.path.join(mask_dir, f)

        # Load image
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize image for constant batch size
        img_resized = cv2.resize(img_rgb, self.img_dim)
        img_tensor = self.preprocess(img_resized)

        # Load mask
        mask = np.array(Image.open(mask_path))
        
        # Resize mask using nearest neighbor to preserve class labels
        mask_resized = cv2.resize(mask, self.img_dim, interpolation=cv2.INTER_NEAREST)
        mask_tensor = torch.from_numpy(mask_resized).long()

        return img_tensor, mask_tensor, img_id

# Create Datasets
train_ds = VOCDataset(train_files)
val_ds = VOCDataset(val_files)

train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Load pretrained FCN model
try:
    model = fcn_resnet50(pretrained=True)
except:
    # PyTorch >= 0.13 API
    from torchvision.models.segmentation import FCN_ResNet50_Weights
    model = fcn_resnet50(weights=FCN_ResNet50_Weights.DEFAULT)
    
model = model.to(device)

# 2. Fine-tune on the training set
criterion = nn.CrossEntropyLoss(ignore_index=255) # Ignore boundary pixels (value 255 in VOC)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

epochs = 5

train_acc_history = []
val_acc_history = []

def calculate_accuracy(preds, labels):
    # preds: (B, C, H, W) -> argmax -> (B, H, W)
    pred_labels = torch.argmax(preds, dim=1)
    valid_mask = labels != 255
    correct = (pred_labels == labels) & valid_mask
    return correct.sum().item(), valid_mask.sum().item()

print("1 & 2. Fine-tuning FCN model...")
for epoch in range(epochs):
    start_time = time.time()
    model.train()
    total_train_correct = 0
    total_train_valid = 0
    for imgs, masks, _ in train_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        
        optimizer.zero_grad()
        # forward pass
        outputs = model(imgs)['out'] 
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        c, v = calculate_accuracy(outputs, masks)
        total_train_correct += c
        total_train_valid += v
        
    train_acc = total_train_correct / total_train_valid if total_train_valid > 0 else 0
    train_acc_history.append(train_acc)

    # Validation
    model.eval()
    total_val_correct = 0
    total_val_valid = 0
    with torch.no_grad():
        for imgs, masks, _ in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)['out']
            c, v = calculate_accuracy(outputs, masks)
            total_val_correct += c
            total_val_valid += v
            
    val_acc = total_val_correct / total_val_valid if total_val_valid > 0 else 0
    val_acc_history.append(val_acc)
    print(f"Epoch {epoch+1}/{epochs} - Train Acc: {train_acc:.4f} - Val Acc: {val_acc:.4f} - Time: {time.time()-start_time:.2f}s")

# Plot training/validation accuracy across epochs
plt.figure()
plt.plot(range(1, epochs+1), train_acc_history, label='Train Accuracy', marker='o')
plt.plot(range(1, epochs+1), val_acc_history, label='Validation Accuracy', marker='s')
plt.xlabel('Epochs')
plt.ylabel('Pixel Accuracy')
plt.title('Training and Validation Accuracy (FCN)')
plt.grid(True)
plt.legend()
plt.savefig('fcn_training_accuracy.png')
plt.close()
print("\nGenerated accuracy chart: fcn_training_accuracy.png")

# 3. Perform forward pass on test set images and metrics
metrics = {'precision': [], 'recall': [], 'ap50': [], 'ap95': [], 'iou': []}

def compute_iou_multiclass(pred, label, ignore=255):
    valid = label != ignore
    pred = pred[valid]
    label = label[valid]
    ious = []
    # Only calculate IoU for classes present in the label or pred
    present_classes = np.unique(np.concatenate((pred, label)))
    for cls in present_classes:
        if cls == ignore: continue
        inter = np.logical_and(pred == cls, label == cls).sum()
        union = np.logical_or(pred == cls, label == cls).sum()
        if union > 0:
            ious.append(inter / union)
    return np.mean(ious) if len(ious)>0 else 0

model.eval()
print("\n3 & 4. Predicting, Evaluating, and Rendering Overlays...")
with torch.no_grad():
    for imgs, masks, img_ids in val_loader:
        imgs = imgs.to(device)
        outputs = model(imgs)['out']
        # 4. Convert model outputs to class masks
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        masks = masks.numpy()
        original_imgs = imgs.cpu().numpy() # [B, 3, H, W] Normalized
        
        for i in range(len(preds)):
            pred = preds[i]
            mask = masks[i]
            img_id = img_ids[i]
            
            # Metrics computation
            valid_mask = mask != 255
            if not np.any(valid_mask): continue
            
            true_labels = mask[valid_mask]
            pred_labels = pred[valid_mask]
            
            # Macro average gives balanced metrics across predicted/ground truth classes
            precision = precision_score(true_labels, pred_labels, average='macro', zero_division=0)
            recall = recall_score(true_labels, pred_labels, average='macro', zero_division=0)
            iou = compute_iou_multiclass(pred, mask)
            
            metrics['precision'].append(precision)
            metrics['recall'].append(recall)
            metrics['iou'].append(iou)
            metrics['ap50'].append(1 if iou >= 0.50 else 0)
            metrics['ap95'].append(1 if iou >= 0.95 else 0)
            
            # Denormalize image for visualization
            inv_mean = [-0.485/0.229, -0.456/0.224, -0.406/0.225]
            inv_std = [1/0.229, 1/0.224, 1/0.225]
            denorm = transforms.Normalize(mean=inv_mean, std=inv_std)
            vis_img = denorm(torch.tensor(original_imgs[i])).permute(1, 2, 0).numpy()
            vis_img = np.clip(vis_img, 0, 1)

            # 5. Overlay predicted masks on input images
            plt.figure(figsize=(15, 5))
            plt.subplot(131); plt.imshow(vis_img); plt.title('Original Image')
            
            # We map classes to a distinct colormap like nipy_spectral
            # Add a vmin/vmax to keep colors consistent for the 20 classes
            plt.subplot(132); plt.imshow(mask, cmap='nipy_spectral', vmin=0, vmax=20); plt.title('Ground Truth')
            
            plt.subplot(133)
            plt.imshow(vis_img) # Base image
            # Overlay pred as an alpha layer
            masked_pred = np.ma.masked_where(pred == 0, pred) # Don't tint the background (class 0)
            plt.imshow(masked_pred, cmap='nipy_spectral', alpha=0.6, vmin=0, vmax=20)
            plt.title('FCN Pred Overlay')
            
            plt.savefig(f"fcn_result_{img_id}.png")
            plt.close()
            
            print(f"[{img_id}] - mIoU: {iou:.4f} - Precision: {precision:.4f} - Recall: {recall:.4f}")

# 6. Compute evaluation metrics
print("\n=== FCN Semantic Segmentation Metrics ===")
print(f"mean IoU (mIoU):     {np.mean(metrics['iou']):.4f}")
print(f"mean Precision:      {np.mean(metrics['precision']):.4f}")
print(f"mean Recall:         {np.mean(metrics['recall']):.4f}")
print(f"mAP@0.5 (approx):    {np.mean(metrics['ap50']):.4f}")
print(f"mAP@0.95 (approx):   {np.mean(metrics['ap95']):.4f}")
print("Tasks completed successfully!")
