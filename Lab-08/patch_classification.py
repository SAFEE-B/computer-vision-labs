import os
import cv2
import numpy as np
import time
import glob
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import precision_score, recall_score
import matplotlib.pyplot as plt

# Paths
base_dir = r"c:\Users\safee\Desktop\WORk\Sem-6\CV-Lab\Lab-8\archive (1)\VOC2012_train_val\VOC2012_train_val"
img_dir = os.path.join(base_dir, "JPEGImages")
mask_dir = os.path.join(base_dir, "SegmentationClass")

# Get list of images with segmentation masks
mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]

# Take a small subset to train on to keep code simple and fast
train_files = mask_files[:10]
test_files = mask_files[10:15]

patch_size = 8
stride = 4

def extract_features(patch):
    features = []
    # 1. Color feature (Hue, Saturation, Value Histograms)
    hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    for i in range(3):
        hist = cv2.calcHist([hsv_patch], [i], None, [8], [0, 256])
        features.extend(hist.flatten())
        
    # 2. Texture feature (Variance of Laplacian)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    features.append(laplacian_var)
    
    # Optional: Sobel
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3).var()
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3).var()
    features.append(sobel_x)
    features.append(sobel_y)
    
    return np.array(features)

def create_dataset(file_list):
    X = []
    y = []
    for f in file_list:
        img_id = f.replace('.png', '')
        img_path = os.path.join(img_dir, img_id + '.jpg')
        mask_path = os.path.join(mask_dir, f)
        
        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None or mask is None:
            continue
            
        h, w = img.shape[:2]
        
        # Sliding window
        for y_idx in range(0, h - patch_size + 1, stride):
            for x_idx in range(0, w - patch_size + 1, stride):
                patch = img[y_idx:y_idx+patch_size, x_idx:x_idx+patch_size]
                mask_patch = mask[y_idx:y_idx+patch_size, x_idx:x_idx+patch_size]
                
                # Ignore ambiguous boundary regions (255)
                valid_mask = mask_patch != 255
                if not valid_mask.any():
                    continue

                feat = extract_features(patch)
                X.append(feat)
                
                # Determine label by majority vote (0 is background, >0 is foreground)
                valid_pixels = mask_patch[valid_mask]
                counts = np.bincount(valid_pixels)
                label = np.argmax(counts)
                
                # Binary classification: Object vs Background
                y.append(1 if label > 0 else 0)
                
    return np.array(X), np.array(y)

print("1. Loading and creating training dataset from a small subset...")
start_train_data = time.time()
X_train, y_train = create_dataset(train_files)
print(f"Extracted {len(X_train)} patches for training. Time: {time.time() - start_train_data:.2f}s")

print("\n2. Training SVM Classifier...")
# We use SVM per user request. (Using RBF kernel as suggested, testing with a smaller C to avoid overfitting)
model = SVC(kernel='rbf', probability=True)
start_train = time.time()
model.fit(X_train, y_train)
print(f"Training completed. Time: {time.time() - start_train:.2f}s")

# Helper function for IoU
def compute_iou(mask1, mask2):
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return intersection / union if union != 0 else 0

def evaluate_and_visualize(file_list):
    print("\n3. Predicting and evaluating on test images...")
    metrics = {'precision': [], 'recall': [], 'ap50': [], 'ap95': [], 'time': []}
    
    for f in file_list:
        start_time = time.time()
        
        img_id = f.replace('.png', '')
        img_path = os.path.join(img_dir, img_id + '.jpg')
        mask_path = os.path.join(mask_dir, f)
        
        img = cv2.imread(img_path)
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None or gt_mask is None:
            continue
            
        h, w = img.shape[:2]
        pred_mask = np.zeros((h, w), dtype=np.uint8)
        
        # Sliding window for prediction
        for y_idx in range(0, h - patch_size + 1, stride):
            for x_idx in range(0, w - patch_size + 1, stride):
                patch = img[y_idx:y_idx+patch_size, x_idx:x_idx+patch_size]
                feat = extract_features(patch)
                
                pred = model.predict([feat])[0]
                pred_mask[y_idx:y_idx+patch_size, x_idx:x_idx+patch_size] = pred
                
        metrics['time'].append(time.time() - start_time)
        
        # Binarize Ground Truth (Background: 0, Object: >0)
        # We ignore 255 for metric computation
        binary_gt = ((gt_mask > 0) & (gt_mask != 255)).astype(np.uint8)
        binary_pred = (pred_mask > 0).astype(np.uint8)
        
        valid_pixel_locs = gt_mask != 255
        true_labels = binary_gt[valid_pixel_locs]
        pred_labels = binary_pred[valid_pixel_locs]
        
        metrics['precision'].append(precision_score(true_labels, pred_labels, zero_division=0))
        metrics['recall'].append(recall_score(true_labels, pred_labels, zero_division=0))
        
        # Compute IoU 
        img_iou = compute_iou(binary_gt, binary_pred)
        # Using approximated mAP (mAP@0.5 -> IoU > 0.5 detected true)
        metrics['ap50'].append(1 if img_iou >= 0.50 else 0)
        metrics['ap95'].append(1 if img_iou >= 0.95 else 0)

        # 4. Visualization
        plt.figure(figsize=(15, 5))
        plt.subplot(131); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.title('Original Image')
        plt.subplot(132); plt.imshow(binary_gt, cmap='hot'); plt.title('Ground Truth Mask')
        plt.subplot(133); plt.imshow(binary_pred, cmap='hot'); plt.title('Predicted Mask')
        
        output_name = f"result_{img_id}.png"
        plt.savefig(output_name)
        plt.close()
        print(f"Processed {img_id} - Time: {metrics['time'][-1]:.2f}s - IoU: {img_iou:.2f}")
        
    print("\n--- Quantitative Metrics ---")
    print(f"Precision: {np.mean(metrics['precision']):.4f}")
    print(f"Recall: {np.mean(metrics['recall']):.4f}")
    print(f"mAP@0.5 (approx): {np.mean(metrics['ap50']):.4f}")
    print(f"mAP@0.95 (approx): {np.mean(metrics['ap95']):.4f}")
    print(f"Processing Time per Image: {np.mean(metrics['time']):.4f}s")
    
evaluate_and_visualize(test_files)
