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

# === Archivo CSV de salida ===
output_csv = "lungs_preprocessed_no_filters_uint8.csv"

# === Encabezado ===
num_pixels = (100 - 18 - 20) * (100 - 13 - 13)
header = [f"pixel_{i}" for i in range(num_pixels)] + ["label"]

# === Función de preprocesamiento SIN FILTROS ===
def preprocess_image(img):
    # 1️⃣ Redimensionar a 100x100
    resized = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)
    # 2️⃣ Recortar (18↑ / 20↓ / 13←→)
    cropped = resized[18:-20, 13:-13]
    # 3️⃣ Convertir a uint8 por consistencia
    uint8_img = cropped.astype(np.uint8)
    return uint8_img.flatten()

# === Escribir CSV ===
with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)

    for label in categories:
        folder = os.path.join(base_dir, label)
        files = [file for file in os.listdir(folder)
                 if file.lower().endswith(('.png', '.jpg', '.jpeg'))]

        print(f"\n📷 Procesando {label} ({len(files)} imágenes)...")
        for file in tqdm(files):
            path = os.path.join(folder, file)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            processed = preprocess_image(img)
            writer.writerow(np.append(processed, label))

print(f"\n✅ Listo! Archivo CSV guardado como: {os.path.abspath(output_csv)}")
