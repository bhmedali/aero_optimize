import rioxarray as rxr

raster = rxr.open_rasterio("data/USA_wind-speed_100m.tif")
print(raster.shape)          # (bands, height, width)
print(raster.rio.resolution())  # pixel size (xres, yres)
