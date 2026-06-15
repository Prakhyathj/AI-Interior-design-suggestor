"""
Interior Design Suggester - FastAPI Backend
Uses CLIP for visual analysis, KMeans for color extraction,
and HuggingFace Inference API for design suggestions.
"""

import os
import io
import logging
import json
from urllib.parse import quote_plus
import numpy as np
import requests
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from PIL import Image
from sklearn.cluster import KMeans
from transformers import CLIPProcessor, CLIPModel
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- App Setup ---
app = FastAPI(title="Interior Design Suggester", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# --- Global model references ---
clip_model = None
clip_processor = None

# --- Predefined labels ---
FURNITURE_ITEMS = [
    "sofa", "bed", "table", "chair", "wardrobe",
    "tv", "bookshelf", "lamp", "rug", "curtains",
    "window", "door", "wooden floor", "tiled floor",
    "vase", "plant", "mirror", "coffee table",
    "ceiling light", "artwork", "desk", "nightstand"
]
ARCHITECTURAL_ITEMS = {
    "window", "door", "wooden floor", "tiled floor", "curtains"
}

MOOD_DESCRIPTORS = [
    "minimalist", "cozy", "modern", "rustic",
    "bohemian", "industrial", "scandinavian", "maximalist"
]

# --- HuggingFace Inference Providers: model:provider pairs to try ---
HF_MODEL_PROVIDERS = [
    "meta-llama/Llama-3.3-70B-Instruct:sambanova",
    "meta-llama/Llama-3.1-8B-Instruct:novita",
    "meta-llama/Llama-3.1-8B-Instruct:sambanova",
]

STYLE_PRESETS = {
    "modern": "clean lines, low clutter, functional furniture",
    "minimalist": "very low clutter, neutral palette, calm open space",
    "rustic": "natural textures, warm tones, handcrafted accents",
    "scandinavian": "light wood, soft neutrals, cozy simplicity",
    "industrial": "metal accents, raw materials, bold contrast",
    "balanced": "practical and broadly appealing interior design",
}


@app.on_event("startup")
async def load_models():
    """Load CLIP model and processor at startup."""
    global clip_model, clip_processor
    logger.info("Loading CLIP model (openai/clip-vit-base-patch32)...")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model.eval()
    logger.info("CLIP model loaded successfully.")


def resize_image(image: Image.Image, max_size: int = 800) -> Image.Image:
    """Resize image keeping aspect ratio, max dimension = max_size."""
    width, height = image.size
    if max(width, height) <= max_size:
        return image
    if width > height:
        new_width = max_size
        new_height = int(height * (max_size / width))
    else:
        new_height = max_size
        new_width = int(width * (max_size / height))
    return image.resize((new_width, new_height), Image.LANCZOS)


def classify_color_tone(r: int, g: int, b: int) -> str:
    """Classify color as warm/cool/neutral using HSV hue and saturation."""
    rgb = np.array([r, g, b], dtype=np.float32) / 255.0
    cmax = float(np.max(rgb))
    cmin = float(np.min(rgb))
    delta = cmax - cmin

    # Low saturation colors are treated as neutral.
    if cmax == 0 or (delta / cmax) < 0.18:
        return "neutral"

    if delta == 0:
        return "neutral"
    if cmax == rgb[0]:
        hue = (60 * ((rgb[1] - rgb[2]) / delta) + 360) % 360
    elif cmax == rgb[1]:
        hue = (60 * ((rgb[2] - rgb[0]) / delta) + 120) % 360
    else:
        hue = (60 * ((rgb[0] - rgb[1]) / delta) + 240) % 360

    if (0 <= hue <= 65) or (300 <= hue <= 360):
        return "warm"
    if 85 <= hue <= 255:
        return "cool"
    return "neutral"


def extract_dominant_colors(image: Image.Image, n_colors: int = 5) -> list[dict]:
    """Extract dominant colors using KMeans clustering with coverage metadata."""
    # Resize to 100x100 for speed
    small = image.resize((100, 100), Image.LANCZOS)
    pixels = np.array(small).reshape(-1, 3).astype(np.float64)

    kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
    kmeans.fit(pixels)

    # Sort by cluster frequency (most common first)
    labels, counts = np.unique(kmeans.labels_, return_counts=True)
    sorted_indices = np.argsort(-counts)
    centers = kmeans.cluster_centers_[sorted_indices]

    total = float(np.sum(counts)) if np.sum(counts) else 1.0
    palette = []
    for order_idx, center in enumerate(centers):
        r, g, b = int(center[0]), int(center[1]), int(center[2])
        hex_color = f"#{r:02X}{g:02X}{b:02X}"
        pct = round((counts[sorted_indices[order_idx]] / total) * 100, 1)
        palette.append({
            "hex": hex_color,
            "percentage": pct,
            "tone": classify_color_tone(r, g, b),
        })

    return palette


def get_clip_image_embedding(image: Image.Image) -> torch.Tensor:
    """Get CLIP image embedding."""
    inputs = clip_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        image_features = clip_model.get_image_features(**inputs)
        if hasattr(image_features, "pooler_output"):
            image_features = image_features.pooler_output
    # Normalize
    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    return image_features


def is_room_image(image_embedding: torch.Tensor) -> tuple[bool, float]:
    """Classify whether an image is a room/interior scene."""
    room_prompts = [
        "a photo of an indoor room",
        "a photo of a bedroom interior",
        "a photo of a living room interior",
        "a photo of furniture inside a room",
    ]
    non_room_prompts = [
        "a photo of a person",
        "a photo of an animal",
        "a photo of food",
        "a photo of a car",
        "a photo of outdoor scenery",
        "a close-up selfie",
    ]

    all_prompts = room_prompts + non_room_prompts
    text_inputs = clip_processor(text=all_prompts, return_tensors="pt", padding=True)

    with torch.no_grad():
        text_features = clip_model.get_text_features(**text_inputs)
        if hasattr(text_features, "pooler_output"):
            text_features = text_features.pooler_output
    text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

    similarities = (image_embedding @ text_features.T).squeeze(0)
    room_sim = torch.max(similarities[: len(room_prompts)]).item()
    non_room_sim = torch.max(similarities[len(room_prompts) :]).item()

    # Convert room-vs-non-room score to probability.
    logits = torch.tensor([non_room_sim, room_sim]) / 0.07
    room_prob = torch.softmax(logits, dim=0)[1].item()

    return room_prob >= 0.60, room_prob


def detect_furniture(image: Image.Image, image_embedding: torch.Tensor) -> list[dict]:
    """Detect furniture/elements via multi-crop CLIP pairwise scoring.

    We evaluate the whole image plus 4 quadrant crops so local elements
    (tv/chair/table) are not missed in wide shots.
    """
    width, height = image.size
    mid_x, mid_y = width // 2, height // 2
    regions = [
        image,
        image.crop((0, 0, mid_x, mid_y)),
        image.crop((mid_x, 0, width, mid_y)),
        image.crop((0, mid_y, mid_x, height)),
        image.crop((mid_x, mid_y, width, height)),
    ]

    pos_prompts = [f"a room with a clearly visible {item}" for item in FURNITURE_ITEMS]
    neg_prompts = [f"a room with no {item}" for item in FURNITURE_ITEMS]
    empty_room_prompts = [
        "an empty white room with no furniture",
        "a vacant unfurnished room",
        "a blank interior space with only walls and floor",
    ]
    furnished_room_prompts = [
        "a furnished living room with multiple furniture items",
        "a bedroom with visible furniture",
        "an interior room with sofa table and chairs",
    ]

    text_inputs = clip_processor(
        text=pos_prompts + neg_prompts + empty_room_prompts + furnished_room_prompts,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():
        text_features = clip_model.get_text_features(**text_inputs)
        if hasattr(text_features, "pooler_output"):
            text_features = text_features.pooler_output
    text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

    n = len(FURNITURE_ITEMS)
    empty_start = 2 * n
    furnished_start = empty_start + len(empty_room_prompts)
    best_scores: dict[str, float] = {}
    best_margins: dict[str, float] = {}

    for region in regions:
        region_inputs = clip_processor(images=region, return_tensors="pt")
        with torch.no_grad():
            region_features = clip_model.get_image_features(**region_inputs)
            if hasattr(region_features, "pooler_output"):
                region_features = region_features.pooler_output
        region_features = region_features / region_features.norm(p=2, dim=-1, keepdim=True)

        sims = (region_features @ text_features.T).squeeze(0)
        pos_sims = sims[:n]
        neg_sims = sims[n:]

        for i, item in enumerate(FURNITURE_ITEMS):
            pos_val = pos_sims[i].item()
            neg_val = neg_sims[i].item()
            margin = pos_val - neg_val
            logits = torch.tensor([neg_val, pos_val]) / 0.06
            prob = torch.softmax(logits, dim=0)[1].item()
            best_scores[item] = max(best_scores.get(item, 0.0), prob)
            best_margins[item] = max(best_margins.get(item, -1.0), margin)

    whole_inputs = clip_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        whole_features = clip_model.get_image_features(**whole_inputs)
        if hasattr(whole_features, "pooler_output"):
            whole_features = whole_features.pooler_output
    whole_features = whole_features / whole_features.norm(p=2, dim=-1, keepdim=True)
    whole_sims = (whole_features @ text_features.T).squeeze(0)
    whole_pos = whole_sims[:n]
    whole_neg = whole_sims[n:2 * n]

    empty_score = torch.max(whole_sims[empty_start:furnished_start]).item()
    furnished_score = torch.max(whole_sims[furnished_start:]).item()
    room_logits = torch.tensor([empty_score, furnished_score]) / 0.07
    furnished_prob = torch.softmax(room_logits, dim=0)[1].item()
    is_likely_empty = furnished_prob < 0.42

    combined_scores: dict[str, float] = {}
    combined_margins: dict[str, float] = {}
    for i, item in enumerate(FURNITURE_ITEMS):
        region_prob = best_scores.get(item, 0.0)
        whole_pos_val = whole_pos[i].item()
        whole_neg_val = whole_neg[i].item()
        whole_margin = whole_pos_val - whole_neg_val
        whole_logits = torch.tensor([whole_neg_val, whole_pos_val]) / 0.06
        whole_prob = torch.softmax(whole_logits, dim=0)[1].item()
        combined = (0.7 * region_prob) + (0.3 * whole_prob)
        combined_margin = (0.7 * best_margins.get(item, -1.0)) + (0.3 * whole_margin)
        combined_scores[item] = combined
        combined_margins[item] = combined_margin

    top_score = max(combined_scores.values()) if combined_scores else 0.0
    if is_likely_empty:
        base_threshold = max(0.65, top_score + 0.02)
    else:
        base_threshold = max(0.52, top_score - 0.035)

    detected = []
    for item, combined in combined_scores.items():
        margin = combined_margins[item]
        if item in ARCHITECTURAL_ITEMS:
            keep = combined >= (base_threshold - 0.01) and margin >= 0.010
        elif item in {"tv", "wardrobe", "bookshelf"}:
            keep = combined >= (base_threshold + 0.04) and margin >= 0.020
        else:
            keep = combined >= base_threshold and margin >= 0.015

        # In likely empty rooms, suppress non-architectural furniture.
        if is_likely_empty and item not in ARCHITECTURAL_ITEMS:
            keep = False

        if keep:
            detected.append({"item": item, "confidence": round(combined, 3)})

    floor_items = [d for d in detected if d["item"] in ["wooden floor", "tiled floor"]]
    if len(floor_items) > 1:
        best_floor = max(floor_items, key=lambda x: x["confidence"])
        detected = [d for d in detected if d["item"] not in ["wooden floor", "tiled floor"]]
        detected.append(best_floor)

    # Filter low-confidence noise and keep concise explainable output.
    detected = [d for d in detected if d["confidence"] >= max(0.50, base_threshold - 0.03)]
    detected.sort(key=lambda x: x["confidence"], reverse=True)

    # Keep top 3-5 items depending on available confidence.
    if len(detected) >= 5:
        return detected[:5]
    if len(detected) >= 3:
        return detected
    return detected[:3]


def classify_mood(image_embedding: torch.Tensor) -> list[dict]:
    """Classify room mood using CLIP embeddings with confidence and explanation."""
    text_prompts = [f"a {mood} style room" for mood in MOOD_DESCRIPTORS]
    text_inputs = clip_processor(text=text_prompts, return_tensors="pt", padding=True)

    with torch.no_grad():
        text_features = clip_model.get_text_features(**text_inputs)
        if hasattr(text_features, "pooler_output"):
            text_features = text_features.pooler_output
    text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

    similarities = (image_embedding @ text_features.T).squeeze(0)
    probs = torch.softmax(similarities / 0.07, dim=0).tolist()

    # Get top 2 moods
    mood_scores = list(zip(MOOD_DESCRIPTORS, probs))
    mood_scores.sort(key=lambda x: x[1], reverse=True)
    top_moods = mood_scores[:2]

    explanation_map = {
        "minimalist": "clean surfaces and restrained visual complexity",
        "cozy": "soft textures and warm, intimate spatial cues",
        "modern": "sleek geometry and contemporary material balance",
        "rustic": "natural textures and earthy material cues",
        "bohemian": "layered decor variety and eclectic visual rhythm",
        "industrial": "hard edges, contrast, and utilitarian finishes",
        "scandinavian": "light palette, airy layout, and functional simplicity",
        "maximalist": "high visual density with many layered accents",
    }

    return [
        {
            "mood": mood,
            "confidence": round(conf, 3),
            "reason": explanation_map.get(mood, "visual patterns aligned with this mood label"),
        }
        for mood, conf in top_moods
    ]


def build_why_text(detected_items: list[dict], colors: list[dict], moods: list[dict]) -> str:
    """Explain suggestion rationale from detected furniture, colors, and mood."""
    elements = ", ".join([d["item"] for d in detected_items[:4]]) if detected_items else "minimal visible furniture"
    palette = ", ".join([c["hex"] for c in colors[:3]]) if colors else "neutral tones"
    mood_text = ", ".join([m["mood"] for m in moods[:2]]) if moods else "balanced"
    return (
        f"Because the room shows {elements}, with dominant colors {palette}, "
        f"and a detected mood leaning {mood_text}, this suggestion prioritizes practical changes that fit the current visual language."
    )


def generate_local_suggestions(
    detected_items: list[dict],
    colors: list[dict],
    moods: list[dict],
    style: str,
) -> list[dict]:
    """Generate deterministic structured suggestions when LLM API is unavailable."""
    palette = [c["hex"] for c in colors[:3]] if colors else ["#D9D9D9", "#8C8C8C", "#2B2B2B"]
    detected_names = [d["item"] for d in detected_items]
    useful_items = [item for item in detected_names if item not in ["wooden floor", "tiled floor"]]

    if len(useful_items) < 3:
        defaults = [
            "sofa", "table", "lamp", "bookshelf", "rug", "curtains",
            "vase", "plant", "coffee table", "mirror",
        ]
        for item in defaults:
            if item not in useful_items:
                useful_items.append(item)
            if len(useful_items) >= 3:
                break

    primary_mood = moods[0]["mood"] if moods else "modern"
    secondary_mood = moods[1]["mood"] if len(moods) > 1 else "cozy"
    why_text = build_why_text(detected_items, colors, moods)

    themes = [
        f"{primary_mood.title()} {style.title()} Reset",
        f"{secondary_mood.title()} Layered {style.title()}",
        f"Practical {style.title()} Refresh",
    ]

    suggestions = []
    for idx, theme in enumerate(themes):
        a, b, c = useful_items[idx % 3], useful_items[(idx + 1) % 3], useful_items[(idx + 2) % 3]
        p1, p2, p3 = palette[idx % 3], palette[(idx + 1) % 3], palette[(idx + 2) % 3]

        idea_query = quote_plus(f"{theme} room redesign")
        item_query = quote_plus(f"{a} {b} {c} {style} room")

        suggestions.append({
            "theme_name": theme,
            "color_palette": [p1, p2, p3],
            "furniture_changes": [
                f"Keep {a} as the anchor piece and reposition for better circulation.",
                f"Upgrade/replace {b} with a cleaner profile matching the palette.",
                f"Introduce a complementary {c} to balance utility and aesthetics.",
            ],
            "lighting_suggestions": [
                "Use one bright ambient source for core visibility.",
                "Add one warm accent lamp near the relaxation zone.",
            ],
            "decor_tips": [
                "Keep at least 20% open floor area for visual breathing room.",
                "Use one texture layer (rug/curtain/throw) to soften the space.",
            ],
            "why_this_suggestion": why_text,
            "links": {
                "pinterest": f"https://www.pinterest.com/search/pins/?q={idea_query}",
                "ikea": f"https://www.ikea.com/us/en/search/?q={item_query}",
                "houzz": f"https://www.houzz.com/photos/query/{idea_query}",
            },
        })

    return suggestions


def generate_suggestions(
    detected_items: list[dict],
    colors: list[dict],
    moods: list[dict],
    style: str,
) -> list[dict]:
    """Generate structured suggestions via HF router with local fallback."""
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        logger.warning("HF_TOKEN not set. Using local fallback suggestions.")
        return generate_local_suggestions(detected_items, colors, moods, style)

    items_str = ", ".join([d["item"] for d in detected_items]) if detected_items else "minimal visible furniture"
    colors_str = ", ".join([c["hex"] for c in colors])
    moods_str = ", ".join([m["mood"] for m in moods])

    system_message = (
        "You are an expert interior designer. Produce concise, practical, actionable redesign plans in strict JSON format only."
    )

    user_message = (
        "Create exactly 3 redesign suggestions for this room in the requested style.\n"
        f"Style preference: {style}.\n"
        f"Detected furniture/elements: {items_str}.\n"
        f"Dominant colors: {colors_str}.\n"
        f"Inferred mood: {moods_str}.\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        "  \"suggestions\": [\n"
        "    {\n"
        "      \"theme_name\": \"...\",\n"
        "      \"color_palette\": [\"#RRGGBB\", \"#RRGGBB\", \"#RRGGBB\"],\n"
        "      \"furniture_changes\": [\"...\", \"...\", \"...\"],\n"
        "      \"lighting_suggestions\": [\"...\", \"...\"],\n"
        "      \"decor_tips\": [\"...\", \"...\"],\n"
        "      \"why_this_suggestion\": \"Explain using detected furniture, dominant colors, and inferred mood.\",\n"
        "      \"links\": {\"pinterest\": \"https://...\", \"ikea\": \"https://...\", \"houzz\": \"https://...\"}\n"
        "    }\n"
        "  ]\n"
        "}\n"
        "Keep wording practical and avoid generic filler."
    )

    headers = {
        "Authorization": "Bearer " + hf_token,
        "Content-Type": "application/json",
    }

    # Use the OpenAI-compatible router endpoint
    chat_url = "https://router.huggingface.co/v1/chat/completions"

    # Try each model:provider pair in the fallback list
    for model_provider in HF_MODEL_PROVIDERS:
        logger.info("Trying model: %s", model_provider)

        chat_payload = {
            "model": model_provider,
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
            "max_tokens": 500,
            "temperature": 0.8,
        }

        try:
            response = requests.post(chat_url, headers=headers, json=chat_payload, timeout=120)
            if response.status_code == 200:
                result = response.json()
                choices = result.get("choices", [])
                if choices:
                    content = choices[0].get("message", {}).get("content", "")
                    if content:
                        try:
                            parsed = json.loads(content)
                            suggestions = parsed.get("suggestions", [])
                            if isinstance(suggestions, list) and suggestions:
                                logger.info("Successfully generated structured suggestions using %s", model_provider)
                                return suggestions[:3]
                        except json.JSONDecodeError:
                            logger.warning("Model returned non-JSON content for %s", model_provider)
            elif response.status_code == 402:
                logger.warning("HF credits depleted for %s", model_provider)
            else:
                logger.warning(
                    "Chat API failed for %s: %s - %s",
                    model_provider, response.status_code, response.text[:300]
                )
        except requests.exceptions.Timeout:
            logger.warning("Request timed out for %s", model_provider)
        except requests.exceptions.RequestException as e:
            logger.warning("Request failed for %s: %s", model_provider, str(e))

    logger.warning("All HuggingFace models failed. Using local fallback suggestions.")
    return generate_local_suggestions(detected_items, colors, moods, style)


@app.post("/analyze")
async def analyze_room(file: UploadFile = File(...), style: str = Form("balanced")):
    """Analyze an uploaded room image and return design suggestions."""
    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        # Step 1 - Preprocess
        logger.info("Step 1: Preprocessing image...")
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        image = image.convert("RGB")
        image = resize_image(image, max_size=800)

        # Step 2 - CLIP feature extraction
        logger.info("Step 2: Extracting CLIP features...")
        image_embedding = get_clip_image_embedding(image)

        # Step 3 - Room validation
        logger.info("Step 3: Validating room image...")
        room_ok, room_prob = is_room_image(image_embedding)
        if not room_ok:
            raise HTTPException(
                status_code=400,
                detail="This does not look like a room photo. Please upload a room interior image.",
            )

        chosen_style = style.strip().lower()
        if chosen_style not in STYLE_PRESETS:
            chosen_style = "balanced"

        # Step 4 - Color extraction
        logger.info("Step 4: Extracting dominant colors...")
        dominant_colors = extract_dominant_colors(image)

        # Step 5 - Furniture detection
        logger.info("Step 5: Detecting furniture/elements...")
        detected_items = detect_furniture(image, image_embedding)

        # Step 6 - Mood classification
        logger.info("Step 6: Classifying room mood...")
        moods = classify_mood(image_embedding)

        # Step 7 - LLM suggestions
        logger.info("Step 7: Generating redesign suggestions via LLM...")
        suggestions = generate_suggestions(detected_items, dominant_colors, moods, chosen_style)

        analysis_summary = {
            "elements": [d["item"] for d in detected_items],
            "colors": [c["hex"] for c in dominant_colors],
            "mood": [m["mood"] for m in moods],
        }

        debug_info = {
            "room_confidence": round(room_prob, 3),
            "room_valid": room_ok,
            "pipeline_steps": [
                {"key": "upload", "label": "Upload Image", "completed": True},
                {
                    "key": "room_validation",
                    "label": "Room Validation",
                    "completed": room_ok,
                    "confidence": round(room_prob, 3),
                },
                {
                    "key": "color_extraction",
                    "label": "Color Extraction",
                    "completed": len(dominant_colors) > 0,
                    "count": len(dominant_colors),
                },
                {
                    "key": "element_detection",
                    "label": "Element Detection",
                    "completed": len(detected_items) > 0,
                    "count": len(detected_items),
                },
                {
                    "key": "mood_classification",
                    "label": "Mood Classification",
                    "completed": len(moods) > 0,
                    "count": len(moods),
                },
                {
                    "key": "suggestion_generation",
                    "label": "Suggestion Generation",
                    "completed": len(suggestions) > 0,
                    "count": len(suggestions),
                },
            ],
        }

        # Step 8 - Return JSON
        logger.info("Analysis complete.")
        return {
            "detected_items": detected_items,
            "dominant_colors": dominant_colors,
            "moods": moods,
            "suggestions": suggestions,
            "analysis_summary": analysis_summary,
            "debug_info": debug_info,
            "style": chosen_style,
        }

    except Exception as e:
        logger.error("Analysis failed: %s", str(e))
        raise HTTPException(status_code=500, detail="Analysis failed: " + str(e))

@app.get("/")
async def root():
    """Serve the main HTML interface."""
    return FileResponse("static/index.html", media_type="text/html")


@app.get("/how")
async def how_page():
    """Serve the explainability page."""
    return FileResponse("static/how.html", media_type="text/html")