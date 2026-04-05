import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import os
import sys
import re
from PIL import Image
from sklearn.model_selection import GroupKFold
import numpy as np
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__)))
from app.ml.age_classifier import AgeClassifier

class AgeDatasetIdentities(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = ['child', 'adult']
        self.data = []
        self.identities = []
        
        for cls_idx, cls_name in enumerate(self.classes):
            cls_path = os.path.join(root_dir, cls_name)
            if not os.path.exists(cls_path):
                continue
            for img_name in os.listdir(cls_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    match = re.match(r'(\d+)', img_name)
                    identity = match.group(1) if match else img_name
                    self.data.append((os.path.join(cls_path, img_name), cls_idx))
                    self.identities.append(identity)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label = self.data[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

def train_model_v3(data_dir, save_path, epochs=40, batch_size=32, lr=0.0002):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    full_dataset = AgeDatasetIdentities(data_dir)
    unique_ids = list(set(full_dataset.identities))
    np.random.seed(42)
    np.random.shuffle(unique_ids)
    
    split_idx = int(0.85 * len(unique_ids))
    train_ids = set(unique_ids[:split_idx])
    val_ids = set(unique_ids[split_idx:])
    
    train_indices = [i for i, id in enumerate(full_dataset.identities) if id in train_ids]
    val_indices = [i for i, id in enumerate(full_dataset.identities) if id in val_ids]
    
    # Aggressive Augmentation for Privacy-Focused Robustness
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)), # Handles different face scales
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.4, hue=0.1),
        transforms.RandomGrayscale(p=0.25),
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)), # Robust against low quality
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = torch.utils.data.Subset(AgeDatasetIdentities(data_dir, transform=train_transform), train_indices)
    val_dataset = torch.utils.data.Subset(AgeDatasetIdentities(data_dir, transform=val_transform), val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # Privacy-First Weighting: Penalize missing children heavily
    all_labels = [full_dataset.data[i][1] for i in train_indices]
    counts = np.bincount(all_labels)
    weights = 1.0 / counts
    weights[0] = weights[0] * 3.0 # Heavy bias towards detecting children correctly
    weights = weights / weights.sum() * 2
    class_weights = torch.FloatTensor(weights).to(device)
    print(f"Privacy-Boosted Class Weights (Child, Adult): {weights}")

    model = AgeClassifier().to(device)
    
    # Multi-stage learning: start frozen
    for param in model.backbone.parameters():
        param.requires_grad = False
    for param in model.backbone.classifier.parameters():
        param.requires_grad = True
        
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.backbone.classifier.parameters(), lr=lr*3)
    
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    
    print("Phase 1: Warmup Classifier Head...")
    for epoch in range(5):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        print(f"Warmup Epoch {epoch+1}/5 complete")

    print("Phase 2: Full Fine-tuning...")
    for param in model.backbone.parameters():
        param.requires_grad = True
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs-5)

    for epoch in range(5, epochs):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_val_acc = 100. * correct / total
        print(f"Epoch {epoch+1}/{epochs} | Val Acc: {epoch_val_acc:.1f}%")
        
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), save_path)
            print(f"--> Saved Best Model ({best_val_acc:.1f}%)")
        
        scheduler.step()

    print(f"Training finished. Best Val Acc: {best_val_acc:.1f}%")

if __name__ == "__main__":
    train_model_v3('dataset/', 'saved_models/age_classifier_best.pth', epochs=50)
