"""1. Read an image and display its dimensions, channels and file size."""
from _common import image_path, show
from image_ops import load_image, image_info

path = image_path()
img = load_image(path)              # cv2.imread -> NumPy array (H, W, 3) in BGR
info = image_info(img, path)

print(f"Image      : {path}")
print(f"Height     : {info['height']} px")
print(f"Width      : {info['width']} px")
print(f"Channels   : {info['channels']}")
print(f"Data type  : {info['dtype']}  (0-255 per channel)")
print(f"Shape      : {img.shape}")
print(f"File size  : {info['file_size_kb']} KB on disk")
print(f"In memory  : {info['memory_bytes'] / 1024:.1f} KB (H x W x C bytes - uncompressed)")
print(f"Pixel (0,0): {img[0, 0]}  <- [B, G, R]")
show("Original", img)
