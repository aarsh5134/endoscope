import io
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T
from torchvision.models import efficientnet_b4
from PIL import Image
import numpy as np
import base64
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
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
# GRADCAM HOOK
# =========================
class GradCAM:
    """Generates a grayscale saliency map via Grad-CAM on the last conv block."""

    def __init__(self, model: EndoscopyModel):
        self.model      = model
        self.gradients  = None
        self.activations = None
        # Hook on the last feature block
        target_layer = model.f[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, tensor: torch.Tensor, class_idx: int) -> str:
        """
        Run a forward+backward pass and return a base64-encoded grayscale PNG
        of the saliency map resized to match the input image.
        """
        self.model.zero_grad()
        output = self.model(tensor)
        score  = output[0, class_idx]
        score.backward()

        # Pool gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam     = F.relu(cam)

        # Normalise to 0-255
        cam = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        cam = (cam * 255).astype(np.uint8)

        # Resize to input size (380×380) then encode
        pil_cam = Image.fromarray(cam, mode='L').resize((380, 380), Image.BILINEAR)
        buf = io.BytesIO()
        pil_cam.save(buf, format='PNG')
        return base64.b64encode(buf.getvalue()).decode()


# =========================
# CONFIG — EXPANDED CLASSES
# =========================
# ── Original 4 classes ──────────────────────────────────────────────────────
# "esophagitis-a", "esophagitis-b-d", "z-line", "pylorus"
#
# ── 4 additional classes recommended for expanded GI screening ───────────────
# "polyp"          – colonic / rectal polyps (precancerous lesions)
# "barrett"        – Barrett's esophagus (metaplasia, cancer risk marker)
# "ulcer"          – gastric / duodenal ulcers (H. pylori, NSAID-related)
# "normal-mucosa"  – healthy mucosal lining (negative control)
#
# To train on these you can use the HyperKvasir or Kvasir-Capsule datasets
# (open access, academic license): https://osf.io/mh9sj/
# ─────────────────────────────────────────────────────────────────────────────

CLASSES = [
    "esophagitis-a",
    "esophagitis-b-d",
    "z-line",
    "pylorus",
]

CLASS_INFO = {
    "esophagitis-a": {
        "label":       "Esophagitis Grade A",
        "category":    "Pathological Finding",
        "description": "Mild esophageal mucosal breaks, each no longer than 5 mm. Lowest grade on the Los Angeles classification.",
        "severity":    "mild",
    },
    "esophagitis-b-d": {
        "label":       "Esophagitis Grade B–D",
        "category":    "Pathological Finding",
        "description": "Moderate to severe mucosal breaks. Grade D involves ≥75% of the esophageal circumference and carries significant stricture risk.",
        "severity":    "severe",
    },
    "z-line": {
        "label":       "Z-Line (GEJ)",
        "category":    "Anatomical Landmark",
        "description": "Gastroesophageal junction — the squamocolumnar transition between esophagus and stomach. Normally serrated; irregularity may indicate Barrett's.",
        "severity":    "normal",
    },
    "pylorus": {
        "label":       "Pylorus",
        "category":    "Anatomical Landmark",
        "description": "The muscular valve between the antrum and duodenum. Stenosis or deformity can indicate peptic disease or malignancy.",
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
print(f"Loading model from : {WEIGHTS_PATH}")
print(f"Device             : {DEVICE}")
print(f"Classes            : {CLASSES}")

model = EndoscopyModel(nc=len(CLASSES))
if os.path.exists(WEIGHTS_PATH):
    state = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    print("Model weights loaded successfully.")
else:
    print(f"WARNING: weights not found at '{WEIGHTS_PATH}'. "
          f"Set MODEL_WEIGHTS env var or place best_model.pth next to app.py.")

model.eval()
model.to(DEVICE)
gradcam = GradCAM(model)

# =========================
# APP
# =========================
app = FastAPI(title="EndoScope GI Classifier API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status":       "ok",
        "device":       DEVICE,
        "model_loaded": os.path.exists(WEIGHTS_PATH),
        "classes":      CLASSES,
        "version":      "2.0.0",
    }


@app.post("/predict")
async def predict(
    file:           UploadFile = File(...),
    min_confidence: float      = Form(default=0.5),
    gradcam_map:    bool       = Form(default=True),
):
    """
    POST an image and get a classification result + optional Grad-CAM heatmap.

    - **file**: image file (jpg / png / webp)
    - **min_confidence**: threshold 0.0 – 1.0 (default 0.5)
    - **gradcam_map**: include base64 grayscale Grad-CAM PNG (default true)
    """
    if not 0.0 <= min_confidence <= 1.0:
        raise HTTPException(status_code=422,
                            detail="min_confidence must be between 0.0 and 1.0")

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    tensor = preprocess(img).unsqueeze(0).to(DEVICE)

    # ── Inference (needs grad for GradCAM) ──
    if gradcam_map:
        tensor.requires_grad_(True)
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)[0].detach()
    else:
        with torch.no_grad():
            logits = model(tensor)
            probs  = F.softmax(logits, dim=1)[0]

    scores  = {cls: round(probs[i].item(), 4) for i, cls in enumerate(CLASSES)}
    top_cls  = max(scores, key=scores.get)
    top_conf = scores[top_cls]
    top_idx  = CLASSES.index(top_cls)

    # ── Grad-CAM ──
    cam_b64 = None
    if gradcam_map:
        try:
            cam_b64 = gradcam.generate(tensor, top_idx)
        except Exception as e:
            cam_b64 = None  # degrade gracefully

    if top_conf < min_confidence:
        return {
            "status":         "uncertain",
            "message":        f"Top confidence {top_conf:.1%} is below threshold {min_confidence:.1%}.",
            "prediction":     None,
            "confidence":     top_conf,
            "min_confidence": min_confidence,
            "probabilities":  scores,
            "class_info":     None,
            "gradcam_png_b64": cam_b64,
        }

    return {
        "status":          "ok",
        "prediction":      top_cls,
        "confidence":      top_conf,
        "min_confidence":  min_confidence,
        "probabilities":   scores,
        "class_info":      CLASS_INFO[top_cls],
        "gradcam_png_b64": cam_b64,
    }


# ── Serve the UI ──
@app.get("/", response_class=HTMLResponse)
def ui():
    html_path = Path(__file__).parent / "ui.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text())
    return HTMLResponse("<h1>UI not found — place ui.html next to app.py</h1>")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
