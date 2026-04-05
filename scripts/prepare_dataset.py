import sys
import os
import cv2
import re
import shutil

# Add project root to path to handle imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from app.ml.face_detection import FaceDetector

def prepare_fgnet(source_dir, target_dir):
    detector = FaceDetector()
    
    # Create target directories
    child_dir = os.path.join(target_dir, 'child')
    adult_dir = os.path.join(target_dir, 'adult')
    os.makedirs(child_dir, exist_ok=True)
    os.makedirs(adult_dir, exist_ok=True)
    
    files = [f for f in os.listdir(source_dir) if f.lower().endswith('.jpg')]
    print(f"Found {len(files)} potential images in {source_dir}")
    
    processed_count = 0
    
    for filename in files:
        # Expected format: 001A02.JPG -> age is 02
        match = re.search(r'A(\d+)', filename)
        if not match:
            continue
            
        age = int(match.group(1))
        label_dir = child_dir if age <= 18 else adult_dir
        
        img_path = os.path.join(source_dir, filename)
        
        try:
            # Detect faces
            faces = detector.detect_faces(img_path)
            
            if not faces:
                print(f"No face detected in {filename}, skipping.")
                continue
                
            # Take the largest face (highest confidence usually works, but FGNET is single-face mostly)
            face = max(faces, key=lambda f: f['confidence'])
            
            # Crop and Resize
            face_crop = face['crop']
            if face_crop.size == 0:
                continue
                
            # Convert back to BGR for OpenCV saving
            face_bgr = cv2.cvtColor(face_crop, cv2.COLOR_RGB2BGR)
            face_resized = cv2.resize(face_bgr, (224, 224))
            
            # Save
            save_path = os.path.join(label_dir, filename)
            cv2.imwrite(save_path, face_resized)
            
            processed_count += 1
            if processed_count % 50 == 0:
                print(f"Processed {processed_count} faces...")
                
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            
    print(f"Finished! Total processed: {processed_count}")

if __name__ == "__main__":
    src = "/Users/kundanvarma/.cache/kagglehub/datasets/aiolapo/fgnet-dataset/versions/1/FGNET/images"
    dest = "dataset/"
    prepare_fgnet(src, dest)
