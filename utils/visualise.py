import cv2
import numpy as np

def visualize_masks(image, masks):
    image = np.array(image)
    overlay = image.copy()

    for mask in masks[:5]:  # limit for clarity
        segmentation = mask["segmentation"]
        color = np.random.randint(0, 255, size=3)
        overlay[segmentation] = color

    blended = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
    return blended
