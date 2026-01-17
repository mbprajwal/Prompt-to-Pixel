import torch
import numpy as np
from PIL import Image
import cv2

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

print("[INFO] Checking device...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {device}")

print("[INFO] Loading SAM model...")
sam = sam_model_registry["vit_h"](
    checkpoint="checkpoints/sam_vit_h_4b8939.pth"
)
sam.to(device=device)

mask_generator = SamAutomaticMaskGenerator(sam)

print("[INFO] Loading test image...")
# Create a dummy test image if you don't have one
image = np.zeros((512, 512, 3), dtype=np.uint8)
image[:] = (255, 255, 255)
cv2.circle(image, (256, 256), 100, (0, 0, 255), -1)

print("[INFO] Generating masks...")
masks = mask_generator.generate(image)

print(f"[SUCCESS] Number of masks generated: {len(masks)}")
