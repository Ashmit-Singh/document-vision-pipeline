import cv2
import numpy as np


class Preprocessor:
    """OpenCV preprocessing: grayscale, deskew, denoise, binarize, border removal."""

    def __init__(self, deskew=True, binarize=True, denoise=True, remove_border=True):
        self.deskew = deskew
        self.binarize = binarize
        self.denoise = denoise
        self.remove_border = remove_border

    def process(self, image):
        if image is None or image.size == 0:
            raise ValueError('Input image is empty or None')
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
        if self.deskew:
            gray = self._deskew(gray)
        if self.denoise:
            gray = cv2.medianBlur(gray, 3)
        if self.binarize:
            gray = cv2.adaptiveThreshold(gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        if self.remove_border:
            gray = self._remove_border(gray)
        return gray

    def process_file(self, path):
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError('Cannot load: ' + str(path))
        return self.process(img)

    def _deskew(self, gray):
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)
        if lines is None:
            return gray
        angles = []
        for rho, theta in lines[:, 0]:
            angle = (theta - np.pi / 2) * (180 / np.pi)
            if abs(angle) < 10:
                angles.append(angle)
        if not angles:
            return gray
        median_angle = float(np.median(angles))
        if abs(median_angle) < 0.1:
            return gray
        h, w = gray.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), median_angle, 1.0)
        return cv2.warpAffine(gray, M, (w, h),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def _remove_border(self, gray, border=5):
        h, w = gray.shape
        return gray[border:h-border, border:w-border]
