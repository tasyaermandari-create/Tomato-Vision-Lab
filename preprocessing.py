
import cv2
import os
import numpy as np


def load_image(image_path):
    """
    Membaca gambar dari lokasi file.
    """

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Gambar tidak ditemukan: {image_path}"
        )

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Gambar gagal dibaca!")

    return image


def resize_image(image, width=800):
    """
    Mengubah ukuran gambar agar lebih mudah diproses.
    """

    height, original_width = image.shape[:2]

    ratio = width / original_width
    new_height = int(height * ratio)

    resized = cv2.resize(
        image,
        (width, new_height),
        interpolation=cv2.INTER_AREA
    )

    return resized


def convert_color(image):
    """
    Mengubah BGR menjadi RGB dan HSV.
    """

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    hsv_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    return rgb_image, hsv_image


def preprocess_image(image_path):
    """
    Melakukan seluruh proses preprocessing.
    """

    # Membaca gambar
    original = load_image(image_path)

    # Mengubah ukuran
    resized = resize_image(original)

    # Mengubah ruang warna
    rgb_image, hsv_image = convert_color(resized)

    return original, rgb_image, hsv_image


if __name__ == "__main__":

    print("Sistem Preprocessing Tomat")
    print("==========================")

    image_path = os.path.join(
        "dataset",
        "mentah",
        "tomat.jpg"
    )

    try:
        original, rgb, hsv = preprocess_image(image_path)

        print("Gambar berhasil diproses!")
        print("Ukuran gambar asli:", original.shape)
        print("Ukuran gambar RGB:", rgb.shape)
        print("Ukuran gambar HSV:", hsv.shape)

    except Exception as error:
        print("Terjadi kesalahan:", error)
