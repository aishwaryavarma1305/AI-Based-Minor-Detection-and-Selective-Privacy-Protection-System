import torch
import os
import sys

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__)))

from app.ml.age_classifier import AgeClassifier

model_path = 'saved_models/age_classifier_best.pth'
if not os.path.exists(model_path):
    print(f"Model not found at {model_path}")
    sys.exit(1)

state_dict = torch.load(model_path, map_location='cpu')
model = AgeClassifier()
model.load_state_dict(state_dict)

print("Checking Model Weights...")
# Check the last layer weights
last_layer_weights = state_dict['backbone.classifier.4.weight']
print(f"Last Layer Weight Shape: {last_layer_weights.shape}")
print(f"Last Layer Weight Mean: {last_layer_weights.mean().item():.6f}")
print(f"Last Layer Weight Std: {last_layer_weights.std().item():.6f}")

# Compare with a fresh model
fresh_model = AgeClassifier()
fresh_weights = fresh_model.state_dict()['backbone.classifier.4.weight']
print("\nFresh Model Weights:")
print(f"Fresh Layer Weight Mean: {fresh_weights.mean().item():.6f}")
print(f"Fresh Layer Weight Std: {fresh_weights.std().item():.6f}")

if torch.equal(last_layer_weights, fresh_weights):
    print("\nWARNING: The saved model is IDENTICAL to a freshly initialized model (not trained).")
else:
    print("\nThe saved model has DIFFERENT weights than a fresh one (trained).")
