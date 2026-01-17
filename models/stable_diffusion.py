import torch
from diffusers import StableDiffusionPipeline

class StableDiffusionGenerator:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print("[INFO] Loading Stable Diffusion model...")
        self.pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        )
        self.pipe = self.pipe.to(self.device)

    def generate(self, prompt: str):
        print(f"[INFO] Generating image for prompt: {prompt}")
        image = self.pipe(prompt).images[0]
        return image
