from models.stable_diffusion import StableDiffusionGenerator
from models.clip_model import CLIPAnalyzer
from models.sam_model import SAMSegmenter
from utils.visualise import visualize_masks

from PIL import Image
import os
import cv2

os.makedirs("output", exist_ok=True)

PROMPT = "A giraffe walking on moon."

def main():
    # 1. Generate image
    sd = StableDiffusionGenerator()
    image = sd.generate(PROMPT)
    image.save("output/generated.png")
    print("[SUCCESS] Image generated and saved.")

    # 2. CLIP analysis
    clip_model = CLIPAnalyzer()
    clip_results = clip_model.analyze(image)

    print("\n[CLIP ANALYSIS]")
    for k, v in sorted(clip_results.items(), key=lambda x: x[1], reverse=True):
        print(f"{k}: {v:.3f}")

    # 3. SAM segmentation
    sam = SAMSegmenter()
    masks = sam.segment(image)

    print(f"\n[INFO] Number of masks detected: {len(masks)}")

    # 4. Visualize segmentation
    segmented_image = visualize_masks(image, masks)
    cv2.imwrite("output/segmentation.png", cv2.cvtColor(segmented_image, cv2.COLOR_RGB2BGR))
    print("[SUCCESS] Segmentation visualization saved.")

if __name__ == "__main__":
    main()
