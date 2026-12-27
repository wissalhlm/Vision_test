
import cv2
import numpy as np


def apply_erosion(image, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.erode(image, kernel, iterations=iterations)


def apply_dilation(image, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(image, kernel, iterations=iterations)


def apply_opening(image, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(
        image, cv2.MORPH_OPEN, kernel, iterations=iterations
    )


def apply_closing(image, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(
        image, cv2.MORPH_CLOSE, kernel, iterations=iterations
    )


def clean_binary_image(image, kernel_size=3):
    return apply_opening(image, kernel_size)


def correct_illumination(gray_image, background_size=151):
    """Top-hat : retire le fond clair non uniforme (doit être plus grand qu'une pièce)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (background_size, background_size))
    return cv2.morphologyEx(gray_image, cv2.MORPH_TOPHAT, kernel)


def clean_pieces(binary_image, kernel_size=5):
    """Closing puis opening : remplit les pièces et enlève le bruit."""
    return apply_opening(apply_closing(binary_image, kernel_size), kernel_size)


if __name__ == "__main__":
    from pathlib import Path
    from preprocessing import load_image, convert_to_grayscale, apply_gaussian_blur, apply_otsu_threshold

    project_dir = Path(__file__).resolve().parent.parent
    original = load_image(project_dir / "dataset" / "coins.png")
    blurred = apply_gaussian_blur(convert_to_grayscale(original))
    _, binary = apply_otsu_threshold(correct_illumination(blurred))
    cleaned = clean_pieces(binary)
    cv2.imwrite(str(project_dir / "results" / "coins_morphology.png"), cleaned)
    print("Image nettoyée enregistrée : results/coins_morphology.png")
