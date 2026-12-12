import io
import pickle
from pathlib import Path

import numpy as np
import PIL.Image
import PIL.ImageOps
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

with (Path(__file__).parent / "mnist_model.pkl").open("rb") as f:
    model = pickle.load(f)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _otsu_threshold(gray: np.ndarray) -> int:
    """Compute Otsu's threshold for an 8-bit grayscale array."""
    hist, _ = np.histogram(
        np.clip(gray, 0, 255).astype(np.uint8).ravel(),
        bins=256,
        range=(0, 256),
    )
    total = gray.size
    sum_total = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    w_b = 0
    max_var = 0.0
    threshold = 0
    for i in range(256):
        w_b += int(hist[i])
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += i * int(hist[i])
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = i
    return threshold


def preprocess_digit_image(pil_image: PIL.Image.Image) -> np.ndarray:
    """Normalize an uploaded digit image to match MNIST 28x28 format."""
    pil_image = PIL.ImageOps.exif_transpose(pil_image)
    if pil_image.mode in ("RGBA", "LA") or (
        pil_image.mode == "P" and "transparency" in pil_image.info
    ):
        rgba = pil_image.convert("RGBA")
        white_bg = PIL.Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        pil_image = PIL.Image.alpha_composite(white_bg, rgba)

    gray = np.array(pil_image.convert("L"), dtype=np.float32)

    # MNIST uses bright digits on a pure-black (0) background; invert light backgrounds.
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.median(border) > 127:
        gray = 255.0 - gray

    # Suppress off-white/textured background noise and stretch foreground to 0..255.
    thresh = _otsu_threshold(gray)
    bg_pixels = gray[gray <= thresh]
    bg_level = float(np.percentile(bg_pixels, 95)) if bg_pixels.size > 0 else 0.0
    clean = np.maximum(gray - bg_level, 0.0)
    max_val = float(clean.max())
    if max_val <= 0:
        raise ValueError("No digit detected in the image.")
    clean = clean / max_val * 255.0

    fg_thresh = max(20.0, (thresh - bg_level) / max_val * 255.0 * 0.5)
    mask = clean > fg_thresh
    if not np.any(mask):
        raise ValueError("No digit detected in the image.")

    # Crop to digit bounding box, fit inside 20x20 preserving aspect ratio, center by mass in 28x28.
    ys, xs = np.where(mask)
    crop = clean[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    if h > w:
        new_h = 20
        new_w = max(1, int(round(w * 20.0 / h)))
    else:
        new_w = 20
        new_h = max(1, int(round(h * 20.0 / w)))

    resampling = (
        PIL.Image.Resampling.BOX if max(h, w) > 20 else PIL.Image.Resampling.LANCZOS
    )
    resized = np.array(
        PIL.Image.fromarray(crop.astype(np.uint8)).resize((new_w, new_h), resampling),
        dtype=np.float32,
    )

    canvas = np.zeros((28, 28), dtype=np.float32)
    mass = float(resized.sum())
    if mass > 0:
        cy = float((np.arange(new_h)[:, None] * resized).sum()) / mass
        cx = float((np.arange(new_w)[None, :] * resized).sum()) / mass
    else:
        cy, cx = new_h / 2.0, new_w / 2.0

    top = max(0, min(28 - new_h, int(round(14.0 - cy))))
    left = max(0, min(28 - new_w, int(round(14.0 - cx))))
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas.reshape(1, -1)


@app.post("/predict-image/")
async def predict_image(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        pil_image = PIL.Image.open(io.BytesIO(contents))
        pil_image.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image file.") from exc

    try:
        img_array = preprocess_digit_image(pil_image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    prediction = model.predict(img_array)
    return {"prediction": int(prediction[0])}

