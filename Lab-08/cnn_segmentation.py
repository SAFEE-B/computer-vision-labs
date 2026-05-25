import os
import cv2
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import precision_score, recall_score
import matplotlib.pyplot as plt

# Paths
base_dir = r"c:\Users\safee\Desktop\WORk\Sem-6\CV-Lab\Lab-8\archive (1)\VOC2012_train_val\VOC2012_train_val"
img_dir = os.path.join(base_dir, "JPEGImages")
mask_dir = os.path.join(base_dir, "SegmentationClass")

mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]

# Subsample to keep execution fast. 
train_files = mask_files[:10]
test_files = mask_files[10:15]

# 1. Load pretrained VGG16 model features
try:
    vgg_model = models.vgg16(pretrained=True).features
except:
    vgg_model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
vgg_model.eval()

preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vgg_model = vgg_model.to(device)

def extract_cnn_features_and_visualize(img_path, visualize=False):
    img = cv2.imread(img_path)
    if img is None: return None, None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    
    input_tensor = preprocess(img_rgb).unsqueeze(0).to(device)
    
    with torch.no_grad():
        x = input_tensor
        shallow_feats = None
        # Forward pass through layers to collect shallow and deep feature maps
        for i, layer in enumerate(vgg_model):
            x = layer(x)
            if i == 3: # Conv1_2 (early layer) => captures edges/color
                shallow_feats = x.clone()
                
        deep_feats = x.clone() # Deepest features => captures regional semantics

        # Expected Visualization: Multiple Feature Maps
        if visualize:
            plt.figure(figsize=(15, 6))
            plt.subplot(1, 4, 1); plt.imshow(img_rgb); plt.title('Original')
            # Visualize a couple of filters from shallow layer
            plt.subplot(1, 4, 2); plt.imshow(shallow_feats[0, 0].cpu().numpy(), cmap='viridis'); plt.title('Shallow map (Edges) [Ch 0]')
            plt.subplot(1, 4, 3); plt.imshow(shallow_feats[0, 5].cpu().numpy(), cmap='viridis'); plt.title('Shallow map (Edges) [Ch 5]')
            # Visualize a filter from deep layer
            plt.subplot(1, 4, 4); plt.imshow(deep_feats[0, 0].cpu().numpy(), cmap='viridis'); plt.title('Deep map (Semantic Region) [Ch 0]')
            num = os.path.basename(img_path).split('.')[0]
            plt.tight_layout()
            plt.savefig(f"cnn_feature_maps_{num}.png")
            plt.close()

        # 4. Upsample (interpolate) final feature map back to input resolution
        upsampled_features = F.interpolate(deep_feats, size=(h, w), mode='bilinear', align_corners=False)
        pixel_features = upsampled_features.squeeze(0).permute(1, 2, 0).cpu().numpy()
        
        return pixel_features, img

def build_dataset_cnn(file_list):
    X = []
    y = []
    for f in file_list:
        img_id = f.replace('.png', '')
        img_path = os.path.join(img_dir, img_id + '.jpg')
        mask_path = os.path.join(mask_dir, f)
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None: continue
        
        features, _ = extract_cnn_features_and_visualize(img_path, visualize=False)
        if features is None: continue
        
        h, w = mask.shape
        stride = 64 # Use large stride to reduce number of pixels for SVM training
        
        for y_idx in range(0, h, stride):
            for x_idx in range(0, w, stride):
                label_val = mask[y_idx, x_idx]
                if label_val == 255: continue # Ignore boundary
                
                feat = features[y_idx, x_idx, :]
                X.append(feat)
                y.append(1 if label_val > 0 else 0)
                
    return np.array(X), np.array(y)

print("1. Extracting CNN features and building training set (from few images)...")
start = time.time()
X_train, y_train = build_dataset_cnn(train_files)
print(f"Extracted {len(X_train)} training pixels. Time: {time.time()-start:.2f}s")

print("\n2. Training SVM Classifier on CNN Features...")
# Using SVC (support vector classifier)
model = SVC(kernel='rbf', probability=True)
start = time.time()
model.fit(X_train, y_train)
print(f"Trained SVM successfully. Time: {time.time()-start:.2f}s")

def compute_iou(mask1, mask2):
    inter = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return inter / union if union > 0 else 0

def predict_and_evaluate(file_list):
    print("\n3. Predicting and Evaluating CNN-based Segmentation...")
    metrics = {'precision': [], 'recall': [], 'ap50': [], 'ap95': [], 'time': []}
    
    for f in file_list:
        start_time = time.time()
        img_id = f.replace('.png', '')
        img_path = os.path.join(img_dir, img_id + '.jpg')
        mask_path = os.path.join(mask_dir, f)
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        # also visualize one image features
        features, img = extract_cnn_features_and_visualize(img_path, visualize=True)
        if mask is None or features is None: continue
        
        h, w, c = features.shape
        flat_features = features.reshape(-1, c)
        
        # Predict in chunks to avoid blowing up memory with massive SVM test matrix
        chunk_size = 20000
        preds = []
        for i in range(0, len(flat_features), chunk_size):
            chunk = flat_features[i:i+chunk_size]
            preds.extend(model.predict(chunk))
        
        pred_mask = np.array(preds).reshape(h, w)
        metrics['time'].append(time.time() - start_time)
        
        binary_gt = ((mask > 0) & (mask != 255)).astype(np.uint8)
        binary_pred = (pred_mask > 0).astype(np.uint8)
        
        valid_pixel_locs = mask != 255
        true_labels = binary_gt[valid_pixel_locs]
        pred_labels = binary_pred[valid_pixel_locs]
        
        metrics['precision'].append(precision_score(true_labels, pred_labels, zero_division=0))
        metrics['recall'].append(recall_score(true_labels, pred_labels, zero_division=0))
        
        img_iou = compute_iou(binary_gt, binary_pred)
        metrics['ap50'].append(1 if img_iou >= 0.50 else 0)
        metrics['ap95'].append(1 if img_iou >= 0.95 else 0)
        
        # Visualize difference between prediction and ground truth
        plt.figure(figsize=(15, 5))
        plt.subplot(131); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.title('Original Image')
        plt.subplot(132); plt.imshow(binary_gt, cmap='gray'); plt.title('GT Mask')
        plt.subplot(133); plt.imshow(binary_pred, cmap='gray'); plt.title('CNN Pred Mask')
        plt.savefig(f"cnn_pred_result_{img_id}.png")
        plt.close()
        
        print(f"[{img_id}] - Time: {metrics['time'][-1]:.2f}s - IoU: {img_iou:.4f}")

    print("\n=== Tasks Comparison: CNN Feature Segmentation Metrics ===")
    print(f"Precision: {np.mean(metrics['precision']):.4f}")
    print(f"Recall: {np.mean(metrics['recall']):.4f}")
    print(f"mAP@0.5 (approx via IoU): {np.mean(metrics['ap50']):.4f}")
    print(f"mAP@0.95 (approx via IoU): {np.mean(metrics['ap95']):.4f}")
    print(f"Processing Time per Image: {np.mean(metrics['time']):.4f}s")

predict_and_evaluate(test_files)
