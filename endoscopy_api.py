import io
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T
from torchvision.models import efficientnet_b4
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import os

# =========================
# MODEL DEFINITION
# must match training exactly
# =========================
class CBAM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(c, c // 16, 1),
            nn.ReLU(),
            nn.Conv2d(c // 16, c, 1)
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        ca = torch.sigmoid(
            self.mlp(x.mean((2, 3), True)) +
            self.mlp(x.amax((2, 3), True))
        )
        x = x * ca
        sa = torch.sigmoid(
            self.spatial(torch.cat([x.mean(1, True), x.amax(1, True)], 1))
        )
        return x * sa


class EndoscopyModel(nn.Module):
    def __init__(self, nc=4):
        super().__init__()
        b = efficientnet_b4(weights=None)
        self.f       = b.features
        self.cbam    = CBAM(1792)
        self.dropout = nn.Dropout(p=0.4)
        self.fc      = nn.Linear(1792, nc)

    def forward(self, x):
        x = self.f(x)
        x = self.cbam(x)
        return self.fc(self.dropout(x.mean((2, 3))))


# =========================
# CONFIG
# =========================
CLASSES = ["esophagitis-a", "esophagitis-b-d", "z-line", "pylorus"]

CLASS_INFO = {
    "esophagitis-a": {
        "label":       "Esophagitis Grade A",
        "category":    "Pathological Finding",
        "description": "Mild esophageal mucosal breaks, each no longer than 5mm.",
        "severity":    "mild",
    },
    "esophagitis-b-d": {
        "label":       "Esophagitis Grade B-D",
        "category":    "Pathological Finding",
        "description": "Moderate to severe mucosal breaks, potentially confluent or involving the full circumference.",
        "severity":    "severe",
    },
    "z-line": {
        "label":       "Z-Line",
        "category":    "Anatomical Landmark",
        "description": "Gastroesophageal junction — the squamocolumnar junction between esophagus and stomach.",
        "severity":    "normal",
    },
    "pylorus": {
        "label":       "Pylorus",
        "category":    "Anatomical Landmark",
        "description": "The valve between stomach and duodenum controlling gastric emptying.",
        "severity":    "normal",
    },
}

WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS", "best_model.pth")
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

preprocess = T.Compose([
    T.Resize((380, 380)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# =========================
# LOAD MODEL
# =========================
print(f"Loading model from: {WEIGHTS_PATH}")
print(f"Device: {DEVICE}")

model = EndoscopyModel(nc=len(CLASSES))
if os.path.exists(WEIGHTS_PATH):
    state = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    print("Model weights loaded successfully.")
else:
    print(f"WARNING: weights file not found at '{WEIGHTS_PATH}'. "
          f"Set MODEL_WEIGHTS env var or place best_model.pth next to app.py.")

model.eval()
model.to(DEVICE)

# =========================
# APP
# =========================
app = FastAPI(title="Endoscopy Classifier API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status":        "ok",
        "device":        DEVICE,
        "model_loaded":  os.path.exists(WEIGHTS_PATH),
        "classes":       CLASSES,
    }


@app.post("/predict")
async def predict(
    file:           UploadFile = File(...),
    min_confidence: float      = Form(default=0.5),
):
    """
    POST an image and get a classification result.

    - **file**: image file (jpg/png)
    - **min_confidence**: minimum confidence threshold (0.0 – 1.0).
      If the top prediction is below this, returns 'uncertain'.
    """
    if min_confidence < 0.0 or min_confidence > 1.0:
        raise HTTPException(
            status_code=422,
            detail="min_confidence must be between 0.0 and 1.0"
        )

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    tensor = preprocess(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)[0]

    scores = {cls: round(probs[i].item(), 4) for i, cls in enumerate(CLASSES)}
    top_cls  = max(scores, key=scores.get)
    top_conf = scores[top_cls]

    if top_conf < min_confidence:
        return {
            "status":          "uncertain",
            "message":         f"Top confidence {top_conf:.1%} is below threshold {min_confidence:.1%}.",
            "prediction":      None,
            "confidence":      top_conf,
            "min_confidence":  min_confidence,
            "probabilities":   scores,
            "class_info":      None,
        }

    return {
        "status":          "ok",
        "prediction":      top_cls,
        "confidence":      top_conf,
        "min_confidence":  min_confidence,
        "probabilities":   scores,
        "class_info":      CLASS_INFO[top_cls],
    }


# Serve the UI
@app.get("/", response_class=HTMLResponse)
def ui():
    html_path = Path(__file__).parent / "ui.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text())
    return HTMLResponse("<h1>UI not found — place ui.html next to app.py</h1>")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)