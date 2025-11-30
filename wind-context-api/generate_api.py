"""
Unified Wind Layout API

Single endpoint: POST /generate

It:
  - builds wind context (using context_api.prepare_site_from_bbox)
  - runs DDPM/UNet inference (using inference_service)
  - returns turbine points (lon/lat)
  - optionally returns the layout mask + preview PNG

Your frontend only needs ONE call to /generate.
"""

from __future__ import annotations

import base64
import io
from typing import Optional, List

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")              # <--- ADD THIS LINE
import matplotlib.pyplot as plt  
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware   # <-- ADD THIS
from pydantic import BaseModel

import context_api
import inference_service

app = FastAPI(title="Unified Wind Layout API", version="0.1.0")

# 🔥 CORS CONFIG – this is what fixes the OPTIONS 405
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # or ["http://localhost:5173"] if you want to restrict
    allow_credentials=True,
    allow_methods=["*"],           # allow POST, OPTIONS, etc.
    allow_headers=["*"],
)



# -------------------------------------------------------------------
# REQUEST / RESPONSE MODELS
# -------------------------------------------------------------------

class GenerateRequest(BaseModel):
    # Same location interface as ContextRequest (but simplified)
    min_lon: Optional[float] = None
    min_lat: Optional[float] = None
    max_lon: Optional[float] = None
    max_lat: Optional[float] = None

    center_lon: Optional[float] = None
    center_lat: Optional[float] = None
    size_km: Optional[float] = 20.0

    name: Optional[str] = None
    threshold: float = 0.5

    include_mask: bool = False
    include_preview: bool = False  # PNG preview (base64)


class GenerateResponse(BaseModel):
    name: str
    context_raster: str
    count: int
    points: List[dict]

    # Optional extras
    mask: Optional[List[List[float]]] = None
    preview_png_base64: Optional[str] = None


# -------------------------------------------------------------------
# INTERNAL HELPERS
# -------------------------------------------------------------------

def _build_bbox_from_request(req: GenerateRequest) -> List[float]:
    """
    Return [min_lon, min_lat, max_lon, max_lat]
    using either explicit bbox or center+size.
    """
    # Explicit bbox
    if all(
        v is not None
        for v in [req.min_lon, req.min_lat, req.max_lon, req.max_lat]
    ):
        return [req.min_lon, req.min_lat, req.max_lon, req.max_lat]

    # Center + size
    if req.center_lon is not None and req.center_lat is not None:
        return context_api.bbox_from_center(
            req.center_lon,
            req.center_lat,
            req.size_km or 20.0,
        )

    raise HTTPException(
        status_code=400,
        detail="Provide either bbox (min/max lon/lat) or center_lon + center_lat.",
    )


def _make_preview_png(context_path: str, layout_mask: np.ndarray) -> str:
    """
    Generates a simple overlay preview:
      - background: wind_norm
      - overlay: layout_mask in red
    Returns: base64-encoded PNG string (without 'data:image/png;base64,' prefix).
    """
    with rasterio.open(context_path) as src:
        ctx = src.read().astype("float32")
        # band 1 is wind_norm, band 2 is allow
        wind = ctx[0]

    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    ax.imshow(wind, cmap="viridis")
    ax.imshow(layout_mask, cmap="Reds", alpha=0.5)
    ax.set_axis_off()
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)

    png_bytes = buf.read()
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return encoded


# -------------------------------------------------------------------
# MAIN ENDPOINT /generate
# -------------------------------------------------------------------

@app.post("/generate", response_model=GenerateResponse)
def generate_layout(req: GenerateRequest):
    """
    One-shot endpoint:

    1) Builds wind context for the requested AOI.
    2) Runs DDPM inference to predict layout.
    3) Converts layout mask → turbine points (lon/lat).
    4) Optionally returns mask and a PNG preview.

    Typical frontend flow:
      - POST /generate with center_lon, center_lat, size_km
      - Render 'points' on a map (Leaflet/Mapbox/etc.)
      - Optionally show preview PNG as <img src="data:image/png;base64,..." />
    """
    # 1) Determine bbox
    bbox = _build_bbox_from_request(req)
    print("BBox:", bbox)
    # 2) Build context (using same logic as /context)
    try:
        site = context_api.prepare_site_from_bbox(
            bbox=bbox,
            name=req.name,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to prepare site: {e}")

    context_path = site.context_path

    # 3) Predict turbine points from context raster
    try:
        points = inference_service.predict_turbine_points_from_context_geotiff(
            context_path=context_path,
            threshold=req.threshold,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    # 4) Optional: layout mask
    mask_list = None
    layout_mask = None
    if req.include_mask or req.include_preview:
        try:
            layout_mask = inference_service.predict_layout_from_context_geotiff(
                context_path=context_path,
                threshold=req.threshold,
            )
            if req.include_mask:
                mask_list = layout_mask.tolist()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to compute layout mask: {e}")

    # 5) Optional: preview PNG (base64)
    preview_b64 = None
    if req.include_preview and layout_mask is not None:
        try:
            preview_b64 = _make_preview_png(context_path, layout_mask)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to generate preview: {e}")

    return GenerateResponse(
        name=site.name,
        context_raster=context_path,
        count=len(points),
        points=points,
        mask=mask_list,
        preview_png_base64=preview_b64,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("generate_api:app", host="0.0.0.0", port=8200, reload=True)
