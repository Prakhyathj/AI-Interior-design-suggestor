# ROOM.AI — AI Interior Design Suggester

ROOM.AI is a polished interior-design analyzer that starts with an animated entry page, validates whether an image is actually a room, detects visible elements, extracts color palettes, infers room mood, and generates redesign suggestions in a modern dark-gold theme.

![Python](https://img.shields.io/badge/Python-3.9+-yellow)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)
![License](https://img.shields.io/badge/License-MIT-blue)

## Highlights

- Animated entry page with a theme-matched intro screen
- Info panel for quick product details without any login flow
- Room vs non-room validation before analysis
- Multi-crop CLIP-based element detection for wider coverage
- Dominant color extraction with KMeans
- Room mood classification
- Redesign suggestions with clickable inspiration links
- **NEW: Dynamic "Explain AI / How It Works" page** — Transparent ML pipeline visualization
- Friendly popup errors instead of technical warnings
- Glassy UI cards and responsive layout

## How It Works

1. Open the entry page and click Start Experience.
2. Upload a room image.
3. The backend checks whether the image looks like a room or interior.
4. The app extracts dominant colors from the image.
5. The app detects visible elements using CLIP with multi-crop analysis.
6. The app classifies the room mood.
7. The app generates 3 redesign suggestions.
8. If Hugging Face suggestions are unavailable, the app falls back to a local suggestion generator so the UI still stays useful.

## Explainability & Transparency

After running an analysis, a new button **"Explain AI / How It Works"** appears in the results. Clicking it takes you to a dynamic explainability page (`/how`) that shows:

- **Room Confidence Score**: Visual indicator of how confident the model is that the image is a room
- **ML Pipeline Visualization**: All 6 steps of the analysis with completion status and metadata
- **Detected Elements**: Top furniture/architectural items with individual confidence bars
- **Color Analysis**: Visual color swatches with hex codes, percentages, and tone classification
- **Mood Classification**: Top mood labels with confidence scores and reasoning
- **Generated Explanation**: Plain-language summary connecting all signals to the final classification

The explainability page uses **client-side localStorage** to persist analysis data, so you can navigate between the analyzer and the explainability view without losing information.

**See [EXPLAINABILITY.md](EXPLAINABILITY.md) for detailed documentation.**

## Core Techniques

- Backend: FastAPI
- Vision model: CLIP (`openai/clip-vit-base-patch32`)
- Element detection: Multi-crop CLIP scoring with paired prompts
- Color extraction: scikit-learn KMeans
- Text suggestions: Hugging Face Inference Providers through the router endpoint
- Fallback suggestions: Local deterministic generator when the external model path fails
- Frontend: Vanilla HTML, CSS, and JavaScript

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Environment File

Create a `.env` file in the project root and add your Hugging Face token if you want to use the remote suggestion provider:

```env
HF_TOKEN=hf_your_token_here
```

If the token is missing or the hosted model path is unavailable, the app automatically uses its built-in local fallback suggestions.

### 3. Run the App

```bash
uvicorn main:app --reload
```

### 4. Open the App

Open:

```text
http://localhost:8000/
```

## First Run Note

The first run downloads the CLIP model from Hugging Face. That takes longer than later runs because the model is cached locally after the first load.

## Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | FastAPI (Python) |
| Vision AI | CLIP (`openai/clip-vit-base-patch32`) |
| Color Analysis | scikit-learn KMeans |
| Suggestions | Hugging Face Inference Providers + local fallback |
| Frontend | Vanilla HTML / CSS / JS |
| UI Style | Dark gold glassmorphism theme |

## Detection Pipeline

```text
Upload Image
    │
    ├── Resize & preprocess
    │
    ├── Room validation
    │   └── Reject non-room images with a clear popup message
    │
    ├── Extract dominant colors
    │
    ├── Multi-crop CLIP element detection
    │   ├── Full image scoring
    │   └── Quadrant crop scoring for local objects
    │
    ├── Room mood classification
    │
    └── Generate redesign suggestions
        ├── Hugging Face router endpoint
        └── Local fallback if the hosted path fails
```

## Frontend Features

- Animated landing page with project overview
- Start Experience button to enter the analyzer
- Info panel with plain-language app details
- Glassy cards and blur effects throughout the UI
- One-column, full-width redesign suggestions for readability
- Clickable redesign links inside suggestion cards
- Popup modal for user-friendly errors

## Project Structure

```text
interior_design_suggester/
├── main.py
├── requirements.txt
├── README.md
├── static/
│   └── index.html
└── scratch/
    ├── test.py
    └── model_test.py
```

## Notes

- The app does not require a login.
- The app is designed for room/interior images; non-room photos are rejected.
- Suggestions are still generated even when the external hosted suggestion path is unavailable.
- The UI uses a single-page flow with an entry screen and analyzer screen.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Non-room image rejected | This is expected; upload an interior photo |
| Suggestions look generic | Add more descriptive room photos for better analysis |
| First launch is slow | CLIP model is downloading and caching |
| HF remote suggestions fail | The app automatically falls back to local suggestions |

## License

MIT — free to use, modify, and distribute.
