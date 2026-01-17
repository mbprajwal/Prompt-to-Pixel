import torch
import numpy as np
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

class SAMSegmenter:
    def __init__(self, checkpoint_path="checkpoints/sam_vit_h.pth"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print("[INFO] Loading SAM model...")
        sam = sam_model_registry["vit_h"](checkpoint=checkpoint_path)
        sam.to(device=self.device)

        self.mask_generator = SamAutomaticMaskGenerator(sam)

    def segment(self, image):
        image_np = np.array(image)
        masks = self.mask_generator.generate(image_np)
        return masks
