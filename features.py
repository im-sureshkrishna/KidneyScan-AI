import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

def extract_features(img):

    img = cv2.resize(img, (256, 256))

    mean = np.mean(img)
    std = np.std(img)
    minimum = np.min(img)
    maximum = np.max(img)

    quantized = img // 8

    glcm = graycomatrix(
        quantized,
        distances=[1],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=32,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(glcm, "contrast").mean()
    correlation = graycoprops(glcm, "correlation").mean()
    energy = graycoprops(glcm, "energy").mean()
    homogeneity = graycoprops(glcm, "homogeneity").mean()
    dissimilarity = graycoprops(glcm, "dissimilarity").mean()
    asm = graycoprops(glcm, "ASM").mean()

    blur = cv2.GaussianBlur(img, (5, 5), 0)

    _, binary = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    cleaned = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )

    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    area = perimeter = circularity = aspect_ratio = 0

    if contours:
        contour = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if perimeter > 0:
            circularity = (4 * np.pi * area) / (perimeter ** 2)

        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h

    edges = cv2.Canny(blur, 50, 150)
    edge_density = np.count_nonzero(edges) / edges.size

    return [
        mean, std, minimum, maximum,
        contrast, correlation, energy,
        homogeneity, dissimilarity, asm,
        area, perimeter, circularity,
        aspect_ratio, edge_density
    ]

feature_names = ['Mean', 'Std', 'Min', 'Max', 'Contrast', 'Correlation', 'Energy', 'Homogeneity', 'Dissimilarity', 'ASM', 'Area', 'Perimeter', 'Circularity', 'Aspect_Ratio', 'Edge_Density']