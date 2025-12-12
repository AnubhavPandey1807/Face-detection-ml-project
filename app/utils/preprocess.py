import io
from PIL import Image
import cv2
import numpy as np




def read_imagefile(file_bytes: bytes) -> Image.Image:
# """Load bytes (from UploadFile.read() or base64-decoded bytes) into a PIL RGB image."""
    return Image.open(io.BytesIO(file_bytes)).convert("RGB")




def pil_to_cv2(pil_img):
# """Convert PIL Image to an OpenCV (BGR) numpy array if needed."""
    arr = np.array(pil_img)
# PIL gives RGB, convert to BGR
    import cv2
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)