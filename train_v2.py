import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import os
import sys
import re
from PIL import Image
from sklearn.model_selection import GroupKFold
import numpy as np

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__)))
from app.ml.age_classifier import AgeClassifier
import matplotlib.pyplot as plt

class AgeDatasetIdentities(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = ['child', 'adult']
        self.data = []
        self.identities = [] # Track Person IDs for clean splitting
        
        for cls_idx, cls_name in enumerate(self.classes):
            cls_path = os.path.join(root_dir, cls_name)
            if not os.path.exists(cls_path):
                continue
            for img_name in os.listdir(cls_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    # FGNET format: 001A02.JPG -> Identity is 001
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

def train_model_v2(data_dir, save_path, epochs=15, batch_size=32, lr=0.0005):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Identity-Aware Splitting (GroupKFold style)
    full_dataset = AgeDatasetIdentities(data_dir)
    if len(full_dataset) == 0:
        print("No data found!")
        return

    # Deterministic split based on Identity
    unique_ids = list(set(full_dataset.identities))
    np.random.seed(42)
    np.random.shuffle(unique_ids)
    
    split_idx = int(0.8 * len(unique_ids))
    train_ids = set(unique_ids[:split_idx])
    val_ids = set(unique_ids[split_idx:])
    
    train_indices = [i for i, id in enumerate(full_dataset.identities) if id in train_ids]
    val_indices = [i for i, id in enumerate(full_dataset.identities) if id in val_ids]
    
    print(f"Train samples: {len(train_indices)}, Val samples: {len(val_indices)}")
    
    # 2. Data Augmentation
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(0.3, 0.3, 0.3),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create subsets
    train_dataset = torch.utils.data.Subset(AgeDatasetIdentities(data_dir, transform=train_transform), train_indices)
    val_dataset = torch.utils.data.Subset(AgeDatasetIdentities(data_dir, transform=val_transform), val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # 3. Calculate Class Weights for imbalance
    all_labels = [full_dataset.data[i][1] for i in train_indices]
    counts = np.bincount(all_labels)
    weights = 1.0 / counts
    weights = weights / weights.sum() * 2
    class_weights = torch.FloatTensor(weights).to(device)
    print(f"Class Weights (Child, Adult): {weights}")

    model = AgeClassifier().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        epoch_train_loss = train_loss / len(train_dataset)
        epoch_train_acc = 100. * correct / total
        
        # Validation
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_val_loss = val_loss / len(val_dataset)
        epoch_val_acc = 100. * correct / total
        
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(epoch_val_acc)
        
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_train_loss:.3f}/{epoch_val_loss:.3f} | Acc: {epoch_train_acc:.1f}%/{epoch_val_acc:.1f}%")
        
        scheduler.step()
        
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"Saved Best Model (Acc: {best_val_acc:.1f}%)")
            
    # Plotting
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Val')
    plt.title('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train')
    plt.plot(history['val_acc'], label='Val')
    plt.title('Accuracy')
    plt.legend()
    plt.savefig('experiments/plots/training_curves_v2.png')
    print(f"Training complete. Curves saved to experiments/plots/training_curves_v2.png")

if __name__ == "__main__":
    train_model_v2('dataset/', 'saved_models/age_classifier_best.pth')
