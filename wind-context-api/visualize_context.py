import rasterio
import matplotlib.pyplot as plt
import numpy as np
from inference_service import predict_layout_from_context_geotiff

context_path = "data/site_artifacts/context_tabarka_test.tif"

# 1) Load bands from context raster
with rasterio.open(context_path) as src:
    ctx = src.read().astype("float32")   # (2, H, W)
    wind = ctx[0]
    allow = ctx[1]

# 2) Run inference (no HTTP, call function directly)
layout = predict_layout_from_context_geotiff(context_path, threshold=0.5)

print("layout shape:", layout.shape, "unique:", np.unique(layout))

# 3) Plot
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(wind, cmap="viridis")
axes[0].set_title("wind_norm")
axes[0].axis("off")

axes[1].imshow(allow, cmap="gray")
axes[1].set_title("allow mask")
axes[1].axis("off")

axes[2].imshow(wind, cmap="viridis")
axes[2].imshow(layout, cmap="Reds", alpha=0.5)
axes[2].set_title("layout over wind_norm")
axes[2].axis("off")

plt.tight_layout()
plt.show()
