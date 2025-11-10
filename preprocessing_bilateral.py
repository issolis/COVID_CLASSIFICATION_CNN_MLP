import os
import cv2
import csv
import numpy as np
from tqdm import tqdm

# === Ruta base ===
base_dir = r"archive/COVID-19_Radiography_Dataset/COVID-19_Radiography_Dataset/"
categories = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]

# === Configuración de imagen ===
img_size = (100, 100)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# === Archivo CSV de salida ===
output_csv = "lungs_preprocessed_b_uint8.csv"

# === Encabezado ===
num_pixels = (100 - 18 - 20) * (100 - 13 - 13)
header = [f"pixel_{i}" for i in range(num_pixels)] + ["label"]

# === Función de preprocesamiento ===
def preprocess_image(img):
    # 1️⃣ Resize a 100x100
    resized = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)
    # 2️⃣ Recorte (18↑ / 20↓ / 13←→)
    cropped = resized[18:-20, 13:-13]
    # 3️⃣ CLAHE + Unsharp Mask
    contrast = clahe.apply(cropped)
    blurred = cv2.GaussianBlur(contrast, (3, 3), 1.0)
    sharp = cv2.addWeighted(contrast, 1.5, blurred, -0.5, 0)
    # Asegurar que los valores sean uint8 (0–255)
    sharp_uint8 = sharp.astype(np.uint8)
    return sharp_uint8.flatten()

# === Escribir CSV ===
with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)

    for label in categories:
        folder = os.path.join(base_dir, label)
        files = [file for file in os.listdir(folder) if file.lower().endswith(('.png', '.jpg', '.jpeg'))]

        print(f"\n🫁 Procesando {label} ({len(files)} imágenes)...")
        for file in tqdm(files):
            path = os.path.join(folder, file)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            processed = preprocess_image(img)
            writer.writerow(np.append(processed, label))

print(f"\n✅ Listo! Archivo CSV guardado como: {os.path.abspath(output_csv)}")
