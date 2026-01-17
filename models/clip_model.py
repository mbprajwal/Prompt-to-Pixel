import torch
import numpy as np

class CLIPAnalyzer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Import clip here so importing this module doesn't fail if the
        # optional `clip` package isn't installed yet.
        try:
            import clip
        except Exception as e:
            raise ImportError(
                "The 'clip' package is required by CLIPAnalyzer but could not be imported. "
                "Install it (e.g. via pip) or ensure it's available in the environment.") from e

        # keep a reference to the clip module for use in other methods
        self.clip = clip

        print("[INFO] Loading CLIP model...")
        self.model, self.preprocess = self.clip.load("ViT-B/32", device=self.device)

        # Candidate concepts (can expand later)
        self.labels = [
            "dog", "cat", "person", "park", "tree",
            "car", "animal", "outdoor", "nature"
        ]

    def analyze(self, image):
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        text_tokens = self.clip.tokenize(self.labels).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            text_features = self.model.encode_text(text_tokens)

            similarity = (image_features @ text_features.T).softmax(dim=-1)

        scores = similarity.cpu().numpy()[0]

        results = dict(zip(self.labels, scores))
        return results


    __all__ = ["CLIPAnalyzer"]
