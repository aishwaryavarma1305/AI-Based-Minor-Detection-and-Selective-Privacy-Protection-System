import torch
import os
import cv2
import logging
import numpy as np
from PIL import Image
from .face_detection import FaceDetector
from .age_classifier import AgeClassifier
from .blur_engine import BlurEngine

# Configuration-like constants could be imported but I'll define them here or use a helper
logger = logging.getLogger(__name__)

class InferencePipeline:
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Initializing InferencePipeline on {self.device}")
        
        self.detector = FaceDetector()
        self.classifier = AgeClassifier().to(self.device)
        
        if model_path and os.path.exists(model_path):
            logger.info(f"Loading age classifier model from {model_path}")
            self.classifier.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            logger.warning("No model path provided or model file missing. Running with uninitialized weights!")
        
        self.classifier.eval()
        self.blur_engine = BlurEngine()

    def process_image(self, image_path, blur_minors=True, child_threshold=None, blur_intensity=None):
        """
        Runs full pipeline: detection -> classification -> optional blurring.
        Supports dynamic thresholds and intensities for industrial-grade flexibility.
        """
        # Load image once
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            # Handle possible encoding issues with Pillow fallback
            pil_img = Image.open(image_path).convert('RGB')
            img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            
        # Detect faces
        faces = self.detector.detect_faces(img_bgr)
        
        # Load active configuration (SOP: Sensitivity Over Privacy)
        from ..config import Config
        THRESHOLD = child_threshold if child_threshold is not None else Config.CHILD_THRESHOLD
        KERNEL_SIZE = blur_intensity if blur_intensity is not None else 21

        results = []
        for face in faces:
            crop = face['crop']
            input_tensor = self.detector.prepare_for_classifier(crop)
            input_tensor = torch.from_numpy(input_tensor).unsqueeze(0).to(self.device)
            
            # Match training normalization (ImageNet standards)
            # train_v3.py uses: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
            input_tensor = (input_tensor - mean) / std
            
            # TTA: Original + Horizontal Flip for robustness
            with torch.no_grad():
                # Original
                out_orig = self.classifier(input_tensor)
                prob_orig = torch.softmax(out_orig, dim=1)
                
                # Flipped
                input_flipped = torch.flip(input_tensor, [3])
                out_flipped = self.classifier(input_flipped)
                prob_flipped = torch.softmax(out_flipped, dim=1)
                
                # Ensemble
                prob = (prob_orig + prob_flipped) / 2
                child_prob = prob[0][0].item()
                adult_prob = prob[0][1].item()
            
            # Privacy-First Classification Logic
            if child_prob >= THRESHOLD:
                age_class = "Child"
                confidence = child_prob
            else:
                age_class = "Adult"
                confidence = adult_prob
            
            face_meta = {
                'box': face['box'],
                'age_class': age_class,
                'confidence': confidence,
                'landmarks': face['landmarks']
            }
            results.append(face_meta)
            
            if blur_minors and age_class == "Child":
                img_bgr = self.blur_engine.apply_circular_blur(
                    img_bgr, 
                    face['box'], 
                    face['landmarks'], 
                    kernel_size=KERNEL_SIZE
                )
        
        return results, img_bgr

    def save_processed_image(self, img, output_path):
        """Saves processed image to disk."""
        cv2.imwrite(output_path, img)
