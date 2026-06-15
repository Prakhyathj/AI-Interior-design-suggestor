import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

FURNITURE_ITEMS = [
    "sofa", "bed", "table", "chair", "wardrobe",
    "TV", "bookshelf", "lamp", "rug", "curtains",
    "wooden floor", "tiled floor"
]

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()

image = Image.open("scratch/furnished_room.jpg").convert("RGB")
inputs = clip_processor(images=image, return_tensors="pt")
with torch.no_grad():
    image_features = clip_model.get_image_features(**inputs)
    if hasattr(image_features, "pooler_output"):
        image_features = image_features.pooler_output
image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

prompts = [f"there is a {item} in this room" for item in FURNITURE_ITEMS]
text_inputs = clip_processor(text=prompts, return_tensors="pt", padding=True)
with torch.no_grad():
    text_features = clip_model.get_text_features(**text_inputs)
    if hasattr(text_features, "pooler_output"):
        text_features = text_features.pooler_output
text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
similarities = (image_features @ text_features.T).squeeze(0).tolist()
print("\n'there is a {} in this room':")
for item, score in zip(FURNITURE_ITEMS, similarities):
    print(f"{item}: {score:.3f}")

prompts2 = [f"a photo of a {item}" for item in FURNITURE_ITEMS]
text_inputs2 = clip_processor(text=prompts2, return_tensors="pt", padding=True)
with torch.no_grad():
    text_features2 = clip_model.get_text_features(**text_inputs2)
    if hasattr(text_features2, "pooler_output"):
        text_features2 = text_features2.pooler_output
text_features2 = text_features2 / text_features2.norm(p=2, dim=-1, keepdim=True)
similarities2 = (image_features @ text_features2.T).squeeze(0).tolist()
print("\n'a photo of a {}':")
for item, score in zip(FURNITURE_ITEMS, similarities2):
    print(f"{item}: {score:.3f}")

