import sys
import os
import torch
import numpy as np

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__)))

from app.ml.inference_pipeline import InferencePipeline

# Redirect output to a file
with open('debug_output.txt', 'w') as f:
    try:
        model_path = 'saved_models/age_classifier_best.pth'
        pipeline = InferencePipeline(model_path=model_path)
        f.write("Pipeline initialized.\n")
        
        test_images = [
            'dataset/child/001A02.JPG',
            'dataset/adult/001A19.JPG'
        ]
        
        for img_path in test_images:
            if not os.path.exists(img_path):
                f.write(f"Missing: {img_path}\n")
                continue
            
            results, _ = pipeline.process_image(img_path, blur_minors=False)
            f.write(f"Results for {img_path}:\n")
            for res in results:
                f.write(f"  Face: {res['age_class']} (Conf: {res['confidence']:.4f})\n")
    except Exception as e:
        f.write(f"CRITICAL ERROR: {str(e)}\n")
        import traceback
        f.write(traceback.format_exc())
