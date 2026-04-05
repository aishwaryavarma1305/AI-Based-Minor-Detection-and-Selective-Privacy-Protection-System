import cv2
import numpy as np

class BlurEngine:
    """
    Handles selective blurring of faces in images.
    """
    
    @staticmethod
    def apply_pixelation_blur(image, box, blocks=10):
        """
        Applies pixelation blur to a specific region.
        """
        x1, y1, x2, y2 = box
        region = image[y1:y2, x1:x2]
        
        # Get dimensions
        h, w = region.shape[:2]
        if h == 0 or w == 0:
            return image
            
        # Resize to small and back to original
        temp = cv2.resize(region, (blocks, blocks), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)
        
        image[y1:y2, x1:x2] = pixelated
        return image

    @staticmethod
    def apply_gaussian_blur(image, box, kernel_size=(51, 51)):
        """
        Applies Gaussian blur to a specific region.
        """
        x1, y1, x2, y2 = box
        region = image[y1:y2, x1:x2]
        
        if region.size == 0:
            return image
            
        blurred = cv2.GaussianBlur(region, kernel_size, 0)
        image[y1:y2, x1:x2] = blurred
        return image

    @staticmethod
    def apply_circular_blur(image, box, landmarks=None, kernel_size=None):
        """
        Applies a circular/elliptical blur centered on the face.
        Supports dynamic kernel sizes for adjustable protection strength.
        """
        x1, y1, x2, y2 = box
        # Ensure coordinates are within image bounds
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        # Extract region of interest (ROI)
        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            return image

        # Calculate kernel size (ensure odd)
        if kernel_size is not None:
            k = int(kernel_size) | 1
            k_size = (k, k)
        else:
            k_w = int((x2 - x1) / 3) | 1
            k_h = int((y2 - y1) / 3) | 1
            k_size = (max(31, k_w), max(31, k_h))
        
        # Blur the ROI
        blurred_roi = cv2.GaussianBlur(roi, k_size, 0)
        
        # Create local mask for circular blur
        mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        center = ((x2 - x1) // 2, (y2 - y1) // 2)
        axes = ((x2 - x1) // 2, (y2 - y1) // 2)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        
        # Apply mask to the ROI
        roi[mask > 0] = blurred_roi[mask > 0]
        image[y1:y2, x1:x2] = roi
        
        return image
