import cv2
import numpy as np
from PIL import Image
from io import BytesIO
import base64


class ShelfImagePreprocessor:
    def __init__(self, target_size: int = 1024):
        self.target_size = target_size

    def load_image(self, source) -> np.ndarray:
        if isinstance(source, bytes):
            arr = np.frombuffer(source, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        elif isinstance(source, Image.Image):
            img = cv2.cvtColor(np.array(source), cv2.COLOR_RGB2BGR)
        else:
            raise ValueError(f"Unsupported type: {type(source)}")
        return img

    def fix_exposure(self, img: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def denoise(self, img: np.ndarray) -> np.ndarray:
        return cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)

    def sharpen(self, img: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(img, (0, 0), 3)
        return cv2.addWeighted(img, 1.5, blurred, -0.5, 0)

    def resize_for_model(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        scale = self.target_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        canvas = np.full((self.target_size, self.target_size, 3), 255, np.uint8)
        y_off = (self.target_size - new_h) // 2
        x_off = (self.target_size - new_w) // 2
        canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
        return canvas

    def to_base64(self, img: np.ndarray) -> str:
        _, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return base64.b64encode(buffer).decode()

    def process(self, source) -> str:
        img = self.load_image(source)
        img = self.fix_exposure(img)
        img = self.denoise(img)
        img = self.sharpen(img)
        img = self.resize_for_model(img)
        return self.to_base64(img)