import cv2
import numpy as np


def apply_gaussian_blur(roi: np.ndarray, kernel_size: int = 51) -> np.ndarray:
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(roi, (kernel_size, kernel_size), 30)


def apply_pixelation(roi: np.ndarray, blocks: int = 10) -> np.ndarray:
    h, w = roi.shape[:2]
    if h < blocks or w < blocks:
        return apply_gaussian_blur(roi)
    temp = cv2.resize(roi, (blocks, blocks), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST) 