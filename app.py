
import cv2

from preprocessing import preprocess_image
from detection import detect_ripeness


# Lokasi gambar tomat
image_path = "dataset/mentah/tomat.jpg"

try:
    # Preprocessing
    original, rgb_image, hsv_image = preprocess_image(
        image_path
    )

    # Deteksi kematangan
    result = detect_ripeness(hsv_image)

    print("\n===== HASIL DETEKSI TOMAT =====")

    print("Kategori:", result["hasil"])

    print("\nPersentase Warna:")

    for warna, nilai in result["persentase"].items():
        print(f"{warna}: {nilai}%")

    print("\nDeteksi berhasil dijalankan!")

except Exception as error:
    print("Terjadi kesalahan:", error)
