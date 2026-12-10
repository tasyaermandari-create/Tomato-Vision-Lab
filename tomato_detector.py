
import os
import cv2
from ultralytics import YOLO


# Lokasi model YOLO
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "models",
    "tomatoACLv1.pt"
)


def load_tomato_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    model = YOLO(MODEL_PATH)

    return model


def detect_tomato(image_bgr, model, confidence=0.25):

    if image_bgr is None:
        return {
            "terdeteksi": False,
            "jumlah": 0,
            "deteksi": []
        }

    results = model.predict(
        source=image_bgr,
        conf=confidence,
        verbose=False
    )

    detections = []

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(box.cls[0])

            class_name = str(
                model.names[class_id]
            ).lower()

            # Model ini ditujukan khusus untuk objek tomat.
            # Jika model hanya memiliki satu kelas,
            # kelas tersebut dianggap sebagai kelas tomat.
            if "tomato" not in class_name and len(model.names) != 1:
                continue

            score = float(box.conf[0])

            coordinates = box.xyxy[0].tolist()

            detections.append({
                "nama": class_name,
                "confidence": round(score * 100, 2),
                "kotak": [
                    int(value) for value in coordinates
                ]
            })

    return {
        "terdeteksi": len(detections) > 0,
        "jumlah": len(detections),
        "deteksi": detections
    }


if __name__ == "__main__":

    print("================================")
    print("     TOMATO OBJECT DETECTOR")
    print("================================")

    try:

        model = load_tomato_model()

        print("\nModel berhasil dimuat!")
        print("Kelas model:", model.names)

        image_path = input(
            "\nMasukkan lokasi gambar yang ingin diuji: "
        ).strip().strip('"')

        image = cv2.imread(image_path)

        if image is None:
            print("Gambar tidak ditemukan atau gagal dibaca.")

        else:

            result = detect_tomato(image, model)

            print("\n===== HASIL DETEKSI =====")

            if result["terdeteksi"]:

                print("Objek tomat berhasil ditemukan!")
                print("Jumlah objek:", result["jumlah"])

                for item in result["deteksi"]:
                    print(
                        "Confidence:",
                        str(item["confidence"]) + "%"
                    )

            else:

                print("Objek tomat tidak ditemukan.")

    except Exception as error:

        print("\nTerjadi kesalahan:", error)
