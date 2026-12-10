
import os
import matplotlib.pyplot as plt

from preprocessing import preprocess_image
from detection import detect_ripeness


# Daftar kategori tomat
kategori_tomat = [
    "mentah",
    "setengah_matang",
    "matang"
]


def tampilkan_hasil(kategori):
    image_path = os.path.join(
        "dataset",
        kategori,
        "tomat.jpg"
    )

    print("\n================================")
    print("KATEGORI DATASET:", kategori.upper())
    print("================================")

    try:
        # Preprocessing gambar
        original, rgb_image, hsv_image = preprocess_image(
            image_path
        )

        # Deteksi kematangan
        result = detect_ripeness(hsv_image)

        print("Hasil deteksi:", result["hasil"])
        print("Persentase warna:")

        for warna, nilai in result["persentase"].items():
            print(f"{warna}: {nilai}%")

        # Membuat visualisasi
        fig, axes = plt.subplots(1, 5, figsize=(18, 5))

        fig.suptitle(
            f"Visualisasi Deteksi Tomat - {kategori.upper()}",
            fontsize=14
        )

        axes[0].imshow(rgb_image)
        axes[0].set_title("Gambar Asli")

        axes[1].imshow(
            result["mask_hijau"],
            cmap="gray"
        )
        axes[1].set_title("Mask Hijau")

        axes[2].imshow(
            result["mask_kuning_oranye"],
            cmap="gray"
        )
        axes[2].set_title("Mask Kuning/Oranye")

        axes[3].imshow(
            result["mask_merah"],
            cmap="gray"
        )
        axes[3].set_title("Mask Merah")

        warna = list(result["persentase"].keys())
        nilai = list(result["persentase"].values())

        axes[4].bar(warna, nilai)
        axes[4].set_title(
            f"Hasil: {result['hasil']}"
        )
        axes[4].set_ylabel("Persentase (%)")
        axes[4].tick_params(
            axis="x",
            labelrotation=45
        )

        for ax in axes:
            if ax != axes[4]:
                ax.axis("off")

        plt.tight_layout()
        plt.show()

    except Exception as error:
        print("Terjadi kesalahan:", error)


# Menampilkan semua kategori
for kategori in kategori_tomat:
    tampilkan_hasil(kategori)
