import torch
import cv2
import numpy as np
import logging
from PIL import Image

try:
    from facenet_pytorch import MTCNN
    HAS_FACENET = True
except ImportError:
    HAS_FACENET = False

logger = logging.getLogger(__name__)

class FaceDetector:
    """
    MTCNN Face Detector for accurate face localization and landmark extraction.
    Prepares crops for the age classification model (224x224).
    """
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.facenet_detector = None
        
        if HAS_FACENET:
            # We initialize with a focus on precision
            self.facenet_detector = MTCNN(
                keep_all=True,
                device=self.device,
                thresholds=[0.6, 0.7, 0.7],
                min_face_size=20,
                post_process=False
            )
        else:
            logger.error("facenet_pytorch not found. Falling back to OpenCV (REDUCED ACCURACY).")

    def detect_faces(self, image_input, target_size=(224, 224), padding=0.2):
        """
        Detects faces, extracts landmarks, aligns the face, and prepares 224x224 crops.
        """
        if isinstance(image_input, str):
            # If path, load it
            img_pil = Image.open(image_input).convert('RGB')
            img_np = np.array(img_pil)
        elif isinstance(image_input, np.ndarray):
            # If array, ensure it's RGB for detector
            img_np = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_np)
        else:
            raise ValueError("image_input must be a path or a numpy array")
            
        faces = []
        
        if self.facenet_detector:
            try:
                # MTCNN Detect
                boxes, probs, landmarks = self.facenet_detector.detect(img_pil, landmarks=True)
                
                if boxes is not None:
                    for i, box in enumerate(boxes):
                        x1, y1, x2, y2 = box.astype(int)
                        lm = landmarks[i]
                        
                        # ALIGNMENT: Rotate and crop based on landmarks
                        aligned_face = self.align_face(img_np, lm, target_size)
                        
                        faces.append({
                            'box': [int(x1), int(y1), int(x2), int(y2)],
                            'landmarks': {
                                'left_eye': lm[0].tolist(),
                                'right_eye': lm[1].tolist(),
                                'nose': lm[2].tolist(),
                                'mouth_left': lm[3].tolist(),
                                'mouth_right': lm[4].tolist(),
                            },
                            'confidence': float(probs[i]),
                            'crop': aligned_face
                        })
            except Exception as e:
                logger.error(f"MTCNN detection failure: {e}")
        
        # Fallback to OpenCV if MTCNN misses
        if not faces:
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            detected = face_cascade.detectMultiScale(gray, 1.1, 4)
            for (x, y, w, h) in detected:
                crop = img_np[y:y+h, x:x+w]
                faces.append({
                    'box': [x, y, x+w, y+h],
                    'landmarks': None,
                    'confidence': 0.5,
                    'crop': cv2.resize(crop, target_size)
                })

        return faces

    def align_face(self, img_np, landmarks, target_size=(224, 224)):
        """
        Affine alignment to canonical pose (eyes horizontal).
        This makes the age classifier significantly more robust against head tilts.
        """
        left_eye = landmarks[0]
        right_eye = landmarks[1]
        
        # Calculate angle between eyes
        dx = right_eye[0] - left_eye[0]
        dy = right_eye[1] - left_eye[1]
        angle = np.degrees(np.arctan2(dy, dx))
        
        # Eye center
        eye_center = (
            (left_eye[0] + right_eye[0]) // 2,
            (left_eye[1] + right_eye[1]) // 2
        )
        
        # Rotation matrix
        M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
        
        # Warp the entire image (could be optimized but okay for now)
        rotated = cv2.warpAffine(img_np, M, (img_np.shape[1], img_np.shape[0]), flags=cv2.INTER_CUBIC)
        
        # Recalculate face box after rotation to crop precisely
        # (Using original box coordinates in rotated frame isn't perfect, 
        # but since we centered on eyes, it's very robust)
        # We'll use a standardized crop around the eyes
        scale = target_size[0] / 128.0 # Baseline scale
        offset_y = int(72 * scale) # Capture more vertical context (forehead/chin)
        offset_x = int(72 * scale) # Balanced horizontal field
        
        y1 = max(0, int(eye_center[1] - offset_y))
        y2 = min(rotated.shape[0], int(eye_center[1] + offset_y * 1.5))
        x1 = max(0, int(eye_center[0] - offset_x))
        x2 = min(rotated.shape[1], int(eye_center[0] + offset_x))
        
        crop = rotated[y1:y2, x1:x2]
        return cv2.resize(crop, target_size)

    def prepare_for_classifier(self, crop):
        """Standard [0, 1] tensor prep."""
        img_array = crop.astype(np.float32) / 255.0
        # Transpose: (H, W, C) -> (C, H, W)
        img_array = np.transpose(img_array, (2, 0, 1))
        return img_array
