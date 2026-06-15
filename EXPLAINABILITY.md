# ROOM.AI — Explainability & How It Works Page

## Overview

ROOM.AI now includes a dynamic **"Explain AI / How It Works"** page (`/how`) that provides real-time transparency into how the ML pipeline analyzed your uploaded room image. After running an analysis, users can click a button to dive deep into the model's reasoning, confidence scores, detected elements, color analysis, mood classification, and suggestion generation logic.

## What's New

### 1. Dynamic Explainability Page (`/static/how.html`)

A visually stunning dark-gold glassmorphism interface that shows:

- **Room Confidence Score**: Visual progress bar displaying the model's confidence that the uploaded image is actually a room (0–100%)
- **Pipeline Visualization**: All 6 ML steps displayed with completion status and metadata:
  - Upload Image
  - Room Validation (with confidence value)
  - Color Extraction (count of dominant colors)
  - Element Detection (count of detected items)
  - Mood Classification (count of mood labels)
  - Suggestion Generation (count of suggestions)
- **Detected Elements**: Top 5 furniture/architectural items with individual confidence bars
- **Color Analysis**: Visual color swatches showing the 5 dominant colors with hex codes, percentages, and tone classification (warm/cool/neutral)
- **Mood Classification**: Top 1-2 mood labels with confidence scores and reason explanations
- **Explanation Section**: Auto-generated plain-language reasoning that connects detected elements, colors, and mood to the final classification

### 2. Backend Integration

**FastAPI Route Added:**
```python
@app.get("/how")
async def how_page():
    """Serve the explainability page."""
    return FileResponse("static/how.html", media_type="text/html")
```

**Enhanced Response Payload:**
The `/analyze` endpoint now includes `debug_info` in its JSON response:
```json
{
  "debug_info": {
    "room_confidence": 0.847,
    "room_valid": true,
    "pipeline_steps": [
      {
        "key": "upload",
        "label": "Upload Image",
        "completed": true
      },
      {
        "key": "room_validation",
        "label": "Room Validation",
        "completed": true,
        "confidence": 0.847
      },
      {
        "key": "color_extraction",
        "label": "Color Extraction",
        "completed": true,
        "count": 5
      },
      // ... additional steps
    ]
  },
  "detected_items": [...],
  "dominant_colors": [...],
  "moods": [...],
  "suggestions": [...],
  "analysis_summary": {...},
  "style": "balanced"
}
```

### 3. Frontend Data Flow

**Step 1: Analysis Completes**
- User uploads image and clicks "Analyze"
- Backend processes the image through the ML pipeline

**Step 2: Store & Continue**
- Frontend receives the full analysis JSON response
- Response is stored in `localStorage` under the key `"analysisData"`
- Analysis results remain visible on the main page (no automatic redirect)

**Step 3: Optional Exploration**
- A new button "**Explain AI / How It Works**" appears at the bottom of the results section
- Clicking it navigates to `/how` and displays the explainability page
- Page reads data from `localStorage` using `JSON.parse(localStorage.getItem("analysisData"))`

**Step 4: Navigation**
- From the `/how` page, two buttons allow navigation:
  - **Regenerate**: Clears stored data and returns to analyzer (query param `?showanalyzer=1` auto-shows the interface)
  - **Back to Analyzer**: Returns to the analyzer with interface pre-loaded

## User Flow

```
1. Enter ROOM.AI
   ↓
2. Click "Start Experience"
   ↓
3. Upload Room Image
   ↓
4. Click "Analyze"
   ↓
5. View Results on Main Page
   ├─ Colors
   ├─ Room Mood
   ├─ Detected Elements
   └─ Redesign Suggestions
   ↓
6. [OPTIONAL] Click "Explain AI / How It Works" Button
   ↓
7. View Dynamic ML Pipeline Breakdown
   ├─ Room Confidence
   ├─ Pipeline Steps (with completion status)
   ├─ Detected Elements (with confidence bars)
   ├─ Color Analysis (with visual swatches)
   ├─ Mood Labels (with reasons)
   └─ Generated Explanation
   ↓
8. Click "Back to Analyzer" to start over or "Regenerate" for new analysis
```

## Technical Implementation

### Files Modified

1. **`main.py`** (Backend)
   - Added `/how` GET route (line 682–685)
   - Enhanced `/analyze` response with `debug_info` (line 622–657)

2. **`static/index.html`** (Frontend)
   - Modified analysis completion handler to store response in localStorage (line 1569)
   - Kept results rendering on the main page (no redirect)
   - Added "Explain AI" button in results section (line 1334–1336)
   - Added button styling (.result-actions, .results-action-btn)
   - Added auto-show logic for `?showanalyzer=1` query param (line 1429–1434)

3. **`static/how.html`** (New Page)
   - Complete explainability interface with glassmorphism styling
   - Dynamic rendering engine that reads from `localStorage.analysisData`
   - Fallback UI for when no analysis data is stored
   - Responsive design supporting desktop, tablet, and mobile

### Data Persistence

- **Storage**: `localStorage` (client-side, persists across page navigations within the same domain)
- **Key**: `"analysisData"`
- **Content**: Full JSON response from `/analyze` endpoint, including all detected items, colors, moods, suggestions, and debug info
- **Lifetime**: Persists until explicitly cleared (via "Regenerate" button) or browser storage is cleared

### UI/UX Features

- **Dark Gold Glassmorphism Theme**: Matches ROOM.AI's existing design language
- **Confidence Bars**: Linear progress indicators showing model confidence values
- **Color Swatches**: Each dominant color displayed with visual representation
- **Step Indicators**: Pipeline steps shown as numbered cards with hover effects
- **Animations**: Fade-in and slide-up animations for smooth reveal
- **Responsive Layout**: Single-column layout on mobile, multi-column on desktop
- **Accessible**: Proper semantic HTML, ARIA labels, keyboard navigation support

## Implementation Details

### Room Confidence Visualization

Shows the exact confidence score from `debug_info.room_confidence` as:
- Large percentage display
- Animated progress bar
- Descriptive text explaining whether validation passed

### Pipeline Step Highlighting

Each of the 6 pipeline steps is rendered dynamically based on actual response data:
- **Completed** steps highlighted with gold gradient and higher opacity
- **Pending** steps shown in muted state (though all steps should be completed after a successful analysis)
- Each step includes metadata:
  - Confidence values (for room validation)
  - Count of outputs (for color, element, mood, suggestion steps)

### Detected Elements Ranking

Top 5 detected items displayed with:
- Item name (capitalized)
- Confidence score (2 decimal places, 0.00–1.00 scale)
- Animated confidence bar
- Context about the detection method

### Color Palette Display

Each of the 5 dominant colors shown in:
- Visual swatch (full-height color block)
- Hex code
- Percentage of image coverage
- Tone classification (warm/cool/neutral)

### Mood Label Explanation

Top moods ranked by confidence with:
- Mood name (minimalist, cozy, modern, etc.)
- Confidence score
- Reason explanation (e.g., "soft textures and warm, intimate spatial cues")
- Animated confidence bar

### Auto-Generated Explanation Section

Plain-language summary built from detected elements, dominant colors, and mood:
- Leading sentence connecting all three signals
- Three supporting bullet points:
  1. Room validation confidence metric
  2. Count and handling of detected elements
  3. Top mood label and its score

Example:
> "Detected sofa and lamp with #D9D9D9, #8C8C8C, #2B2B2B and warm tones -> classified as cozy.
> - Room validation confidence: 84.7%.
> - Detected 5 elements and kept the strongest matches for explainability.
> - Top mood: cozy (0.76)."

## Constraints & Design Decisions

- **No Heavy Frameworks**: Pure HTML + CSS + Vanilla JavaScript
- **Client-Side Storage**: Uses localStorage to avoid additional server state management
- **Fast & Lightweight**: Page loads instantly from cached HTML with dynamic rendering
- **Backward Compatible**: Existing analysis flow unchanged; new page is optional
- **Fallback UI**: If no data is stored, shows friendly message directing user to analyzer

## Files Structure

```
interior_design_suggester/
├── main.py                          (Updated with /how route & debug_info)
├── requirements.txt
├── README.md
├── EXPLAINABILITY.md               (This file)
├── static/
│   ├── index.html                  (Updated with button & data store)
│   ├── how.html                    (New explainability page)
│   └── ...
└── ...
```

## Testing Recommendations

1. **Happy Path**: Upload image → View analysis → Click "Explain AI" → Verify all fields populate correctly
2. **Data Accuracy**: Compare values on explainability page with raw API response
3. **Navigation**: Test "Back to Analyzer" and "Regenerate" buttons
4. **Responsiveness**: Test on mobile, tablet, and desktop viewports
5. **Empty State**: Visit `/how` without running analysis first; verify empty-state message
6. **localStorage Expiry**: Clear browser storage and verify fallback UI appears
7. **Cross-Tab**: Open analyzer in one tab, `/how` in another; verify data sync via shared localStorage

## Future Enhancements

- Add export functionality (PDF report of analysis)
- Include visualizations of CLIP embedding space
- Add comparison between similar room types
- Enable "save analysis" functionality for later reference
- Provide API documentation for the explainability data schema

## Summary

The explainability page transforms ROOM.AI from a black-box design suggester into a **transparent, interpretable AI system**. Users can now:
- Understand why the model classified their room the way it did
- See confidence scores for every major decision point
- Inspect the exact elements, colors, and moods that fed into the suggestions
- Trace the complete ML pipeline in a beautiful, interactive interface

This builds trust, enables debugging, and demonstrates the power of modern AI in design applications.
