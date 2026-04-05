import torch
import os
import sys

# Add project root to path to import AgeClassifier
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from app.ml.age_classifier import AgeClassifier

def generate_dummy():
    model = AgeClassifier()
    os.makedirs('saved_models', exist_ok=True)
    save_path = 'saved_models/age_classifier_best.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Dummy model generated at {save_path}")

if __name__ == "__main__":
    generate_dummy()
