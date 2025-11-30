import requests
import numpy as np

GENERATE_URL = "http://localhost:8200/generate"

def test_generate():
    payload = {
        "center_lon": 9.253,
        "center_lat": 36.957,
        "size_km": 20.0,
        "name": "tabarka_demo",
        "threshold": 0.5,
        "include_mask": True,      # set False if you only care about points
        "include_preview": True   # set True if you want a base64 PNG
    }

    print("Requesting /generate from unified API...")
    r = requests.post(GENERATE_URL, json=payload)
    print("Status:", r.status_code)
    print("Raw response (truncated):", r.text[:300], "...\n")

    r.raise_for_status()
    data = r.json()

    print("✅ Parsed response keys:", list(data.keys()))
    print("Name           :", data["name"])
    print("Context raster :", data["context_raster"])
    print("Points count   :", data["count"])

    points = data["points"]
    print("First 5 points :", points[:5])

    # If mask was requested, inspect it
    mask = data.get("mask")
    if mask is not None:
        mask_arr = np.array(mask, dtype="float32")
        print("\n[LAYOUT MASK]")
        print("Mask shape      :", mask_arr.shape)
        print("Mask min/max    :", mask_arr.min(), mask_arr.max())
        print("Fraction of ones:", (mask_arr > 0.5).mean())
        print("First row (20)  :", mask_arr[0, :20])

    # If preview was requested, just confirm it exists
    preview_b64 = data.get("preview_png_base64")
    if preview_b64:
        print("\n[PREVIEW]")
        print("Preview PNG base64 length:", len(preview_b64))

if __name__ == "__main__":
    test_generate()
