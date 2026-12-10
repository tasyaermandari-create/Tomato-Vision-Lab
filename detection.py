
import cv2
import numpy as np


def clean_mask(mask):
    """
    Membersihkan noise pada hasil segmentasi.
    """

    kernel = np.ones((5, 5), np.uint8)

    # Menghilangkan noise kecil
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Mengisi lubang kecil pada objek
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    return mask


def detect_tomato_colors(hsv_image):
    """
    Mendeteksi warna hijau, kuning/oranye,
    dan merah menggunakan HSV.
    """

    # Rentang warna hijau
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])

    # Rentang warna kuning dan oranye
    lower_yellow = np.array([15, 40, 40])
    upper_yellow = np.array([34, 255, 255])

    # Rentang warna merah bagian pertama
    lower_red1 = np.array([0, 40, 40])
    upper_red1 = np.array([10, 255, 255])

    # Rentang warna merah bagian kedua
    lower_red2 = np.array([170, 40, 40])
    upper_red2 = np.array([179, 255, 255])

    # Membuat mask setiap warna
    green_mask = cv2.inRange(
        hsv_image, lower_green, upper_green
    )

    yellow_mask = cv2.inRange(
        hsv_image, lower_yellow, upper_yellow
    )

    red_mask1 = cv2.inRange(
        hsv_image, lower_red1, upper_red1
    )

    red_mask2 = cv2.inRange(
        hsv_image, lower_red2, upper_red2
    )

    red_mask = cv2.bitwise_or(
        red_mask1, red_mask2
    )

    # Membersihkan mask
    green_mask = clean_mask(green_mask)
    yellow_mask = clean_mask(yellow_mask)
    red_mask = clean_mask(red_mask)

    return green_mask, yellow_mask, red_mask


def calculate_percentage(green_mask, yellow_mask, red_mask):
    """
    Menghitung persentase warna yang terdeteksi.
    """

    green_pixels = cv2.countNonZero(green_mask)
    yellow_pixels = cv2.countNonZero(yellow_mask)
    red_pixels = cv2.countNonZero(red_mask)

    total_pixels = (
        green_pixels + yellow_pixels + red_pixels
    )

    if total_pixels == 0:
        return {
            "hijau": 0,
            "kuning_oranye": 0,
            "merah": 0
        }

    green_percentage = (
        green_pixels / total_pixels
    ) * 100

    yellow_percentage = (
        yellow_pixels / total_pixels
    ) * 100

    red_percentage = (
        red_pixels / total_pixels
    ) * 100

    return {
        "hijau": round(green_percentage, 2),
        "kuning_oranye": round(yellow_percentage, 2),
        "merah": round(red_percentage, 2)
    }


def classify_ripeness(percentages):
    """
    Menentukan tingkat kematangan tomat.
    """

    green = percentages["hijau"]
    red = percentages["merah"]

    if green >= 60:
        return "MENTAH"

    elif red >= 60:
        return "MATANG"

    else:
        return "SETENGAH MATANG"


def detect_ripeness(hsv_image):
    """
    Menjalankan seluruh proses deteksi.
    """

    green_mask, yellow_mask, red_mask = (
        detect_tomato_colors(hsv_image)
    )

    percentages = calculate_percentage(
        green_mask,
        yellow_mask,
        red_mask
    )

    result = classify_ripeness(percentages)

    return {
        "hasil": result,
        "persentase": percentages,
        "mask_hijau": green_mask,
        "mask_kuning_oranye": yellow_mask,
        "mask_merah": red_mask
    }
