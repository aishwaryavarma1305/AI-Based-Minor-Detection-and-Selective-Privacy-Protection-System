import sys
import os
import torch

# Add current directory to path
sys.path.append(os.path.join(os.path.dirname(__file__)))

from app.ml.inference_pipeline import InferencePipeline

pipeline = InferencePipeline(model_path='saved_models/age_classifier_best.pth')

test_images = [
    'dataset/child/001A02.JPG',
    'dataset/child/001A05.JPG',
    'dataset/adult/001A19.JPG',
    'dataset/adult/001A22.JPG'
]

for img_path in test_images:
    print(f"Testing {img_path}")
    results, _ = pipeline.process_image(img_path, blur_minors=False)
    for res in results:
        print(f"  Face: {res['age_class']} (Confidence: {res['confidence']:.4f})")
