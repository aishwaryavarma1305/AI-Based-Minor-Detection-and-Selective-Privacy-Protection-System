import torch
import torch.nn as nn
from facenet_pytorch import InceptionResnetV1

class AgeClassifier(nn.Module):
    """
    Robust Age Classification Model using InceptionResnetV1 as a feature extractor.
    This architecture matches the trained state_dict keys and layer dimensions.
    
    Structure:
    - Backbone: InceptionResnetV1 (Pretrained on VGGFace2)
    - Classifier Head: Heterogeneous layer stacking (Dense, ReLU, Dropout, Softmax)
    """
    def __init__(self, num_classes=2):
        super(AgeClassifier, self).__init__()
        
        # 1. Initialize InceptionResnetV1 backbone
        # classify=True is required to match the saved 'backbone.logits' weights (8631 classes)
        self.backbone = InceptionResnetV1(
            pretrained='vggface2', 
            classify=True
        )
        
        # 2. Define Classifier Head
        # Dimensions: 512 (Inception Features) -> 256 -> num_classes
        # Indices 0 and 3 are Linear, 1 is ReLU, 2 is Dropout
        self.classifier_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        """
        Extracts features from the backbone and passes them through the classification head.
        Handles switching InceptionResnetV1 between classification and feature mode.
        """
        # Save original state
        original_classify = self.backbone.classify
        
        # Temporarily disable backbone's internal classification head to get the 
        # 512-dimensional feature vector from 'last_bn'
        self.backbone.classify = False
        features = self.backbone(x)
        
        # Restore original state (for transparency/side-effect safety)
        self.backbone.classify = original_classify
        
        # Process features through our custom age classification head
        return self.classifier_head(features)

def get_model(num_classes=2):
    """Factory function for model creation."""
    return AgeClassifier(num_classes=num_classes)
