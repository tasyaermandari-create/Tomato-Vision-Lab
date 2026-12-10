
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import os
import hashlib

from datetime import datetime
from ultralytics import YOLO


# ==================================================
# 1. KONFIGURASI APLIKASI
# ==================================================

st.set_page_config(
    page_title="Tomato Vision Lab",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "tomatoACLv1.pt"
)


# ==================================================
# 2. CSS / DESAIN WEBSITE
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #F6F8F5;
}

[data-testid="stSidebar"] {
    background-color: #173D30;
}

[data-testid="stSidebar"] * {
    color: white;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #173D30;
}

.subtitle {
    color: #718078;
    font-size: 15px;
}

.hero {
    background: linear-gradient(120deg, #173D30, #28664B);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
}

.hero p {
    color: #E0EFE5;
    font-size: 15px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #E4EBE4;
    margin-bottom: 10px;
}

.metric-label {
    color: #718078;
    font-size: 13px;
}

.metric-value {
    color: #173D30;
    font-size: 27px;
    font-weight: 800;
}

.section-title {
    color: #173D30;
    font-size: 22px;
    font-weight: 700;
}

div.stButton > button {
    background-color: #28664B;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px;
    font-weight: 700;
}

div.stButton > button:hover {
    background-color: #173D30;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. SESSION STATE
# ==================================================

defaults = {
    "history": [],
    "image_rgb": None,
    "image_name": None,
    "result": None,
    "image_signature": None,
    "tomato_crop_rgb": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# 4. MEMUAT MODEL YOLO
# ==================================================

@st.cache_resource
def load_tomato_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    return YOLO(MODEL_PATH)


# ==================================================
# 5. FUNGSI DETEKSI TOMAT DENGAN YOLO
# ==================================================

def detect_tomato(image, model, confidence=0.25):

    results = model.predict(
        source=image,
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

            if "tomato" not in class_name:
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


# ==================================================
# 6. FUNGSI SEGMENTASI WARNA HSV
# ==================================================

def clean_mask(mask):

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    return mask


def detect_tomato_colors(hsv_image):

    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])

    lower_yellow = np.array([15, 40, 40])
    upper_yellow = np.array([34, 255, 255])

    lower_red1 = np.array([0, 40, 40])
    upper_red1 = np.array([10, 255, 255])

    lower_red2 = np.array([170, 40, 40])
    upper_red2 = np.array([179, 255, 255])

    green_mask = cv2.inRange(
        hsv_image,
        lower_green,
        upper_green
    )

    yellow_mask = cv2.inRange(
        hsv_image,
        lower_yellow,
        upper_yellow
    )

    red_mask1 = cv2.inRange(
        hsv_image,
        lower_red1,
        upper_red1
    )

    red_mask2 = cv2.inRange(
        hsv_image,
        lower_red2,
        upper_red2
    )

    red_mask = cv2.bitwise_or(
        red_mask1,
        red_mask2
    )

    green_mask = clean_mask(green_mask)
    yellow_mask = clean_mask(yellow_mask)
    red_mask = clean_mask(red_mask)

    return green_mask, yellow_mask, red_mask


# ==================================================
# 7. MENGHITUNG PERSENTASE WARNA
# ==================================================

def calculate_percentage(
    green_mask,
    yellow_mask,
    red_mask
):

    green_pixels = cv2.countNonZero(green_mask)
    yellow_pixels = cv2.countNonZero(yellow_mask)
    red_pixels = cv2.countNonZero(red_mask)

    total_pixels = (
        green_pixels +
        yellow_pixels +
        red_pixels
    )

    if total_pixels == 0:
        return {
            "hijau": 0,
            "kuning_oranye": 0,
            "merah": 0
        }

    return {
        "hijau": round(
            green_pixels / total_pixels * 100, 2
        ),
        "kuning_oranye": round(
            yellow_pixels / total_pixels * 100, 2
        ),
        "merah": round(
            red_pixels / total_pixels * 100, 2
        )
    }


# ==================================================
# 8. KLASIFIKASI KEMATANGAN
# ==================================================

def classify_ripeness(percentages):

    green = percentages["hijau"]
    yellow = percentages["kuning_oranye"]
    red = percentages["merah"]

    if green + yellow + red == 0:
        return "TIDAK DIKENALI"

    if green >= 60:
        return "MENTAH"

    elif red >= 60:
        return "MATANG"

    else:
        return "SETENGAH MATANG"


# ==================================================
# 9. FUNGSI DETEKSI KEMATANGAN
# ==================================================

def detect_ripeness(hsv_image):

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


# ==================================================
# 10. FUNGSI MEMBACA GAMBAR
# ==================================================

def read_uploaded_image(uploaded_file):

    if uploaded_file is None:
        return None

    file_bytes = np.asarray(
        bytearray(uploaded_file.getvalue()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        return None

    height, width = image.shape[:2]

    if width > 1000:

        ratio = 1000 / width

        image = cv2.resize(
            image,
            (1000, int(height * ratio)),
            interpolation=cv2.INTER_AREA
        )

    return image


# ==================================================
# 11. MENAMPILKAN HASIL KLASIFIKASI
# ==================================================

def show_detection_result(result):

    if result is None:
        return

    st.divider()

    st.markdown("### Hasil Klasifikasi")

    kategori = result["hasil"]

    if kategori == "MENTAH":

        st.success("🟢 TOMAT MENTAH")

    elif kategori == "SETENGAH MATANG":

        st.warning("🟠 TOMAT SETENGAH MATANG")

    elif kategori == "MATANG":

        st.success("🔴 TOMAT MATANG")

    else:

        st.error("Kematangan tidak berhasil dikenali.")

    st.markdown("### Persentase Warna")

    p = result["persentase"]

    c1, c2, c3 = st.columns(3)

    c1.metric("🟢 Hijau", f"{p['hijau']}%")

    c2.metric(
        "🟠 Kuning/Oranye",
        f"{p['kuning_oranye']}%"
    )

    c3.metric("🔴 Merah", f"{p['merah']}%")

    st.bar_chart(p)

    st.info(
        "Persentase dihitung dari piksel yang masuk "
        "ke mask warna HSV pada area potongan objek. "
        "Kotak deteksi YOLO masih mungkin mencakup "
        "sebagian latar belakang."
    )


# ==================================================
# 12. SIDEBAR NAVIGASI
# ==================================================

with st.sidebar:

    st.markdown("# 🍅 Tomato")
    st.markdown("### VISION LAB")

    st.caption("Computer Vision Application")

    st.divider()

    menu = st.radio(
        "NAVIGASI",
        [
            "Dashboard",
            "Deteksi Tomat",
            "Image Processing",
            "Color Segmentation",
            "Color Histogram",
            "Riwayat Analisis"
        ]
    )

    st.divider()

    st.markdown("**Metode yang digunakan**")
    st.caption("• YOLO Object Detection")
    st.caption("• OpenCV")
    st.caption("• HSV Color Space")
    st.caption("• Gaussian Blur")
    st.caption("• Canny Edge Detection")
    st.caption("• Morphological Operations")

    st.divider()

    st.caption("Tomato Vision Lab © 2026")


# ==================================================
# 13. DASHBOARD
# ==================================================

if menu == "Dashboard":

    st.markdown(
        '<div class="hero">'
        '<h1>🍅 Tomato Vision Lab</h1>'
        '<p>Sistem Analisis dan Deteksi Kematangan '
        'Buah Tomat Menggunakan Computer Vision.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">'
        'Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Aplikasi ini digunakan untuk mengenali objek "
        "tomat dan menganalisis tingkat kematangannya "
        "berdasarkan warna."
    )

    total = len(st.session_state.history)

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-label">Total Analisis</div>'
            f'<div class="metric-value">{total}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-label">Metode Deteksi</div>'
            '<div class="metric-value">YOLO</div>'
            '</div>',
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-label">Kategori Tomat</div>'
            '<div class="metric-value">3</div>'
            '</div>',
            unsafe_allow_html=True
        )

    st.markdown("### Fitur Computer Vision")

    col1, col2 = st.columns(2)

    with col1:

        st.info(
            "**YOLO Object Detection**\n\n"
            "Mengenali objek tomat pada gambar."
        )

        st.success(
            "**Color Segmentation**\n\n"
            "Memisahkan warna hijau, kuning/oranye, "
            "dan merah menggunakan HSV."
        )

    with col2:

        st.warning(
            "**Color Histogram**\n\n"
            "Menampilkan distribusi intensitas warna."
        )

        st.info(
            "**Ripeness Classification**\n\n"
            "Mengklasifikasikan tomat menjadi mentah, "
            "setengah matang, dan matang."
        )

    st.markdown("### Alur Sistem")

    st.markdown("""
    1. Upload gambar atau ambil foto menggunakan kamera.
    2. YOLO mendeteksi objek tomat.
    3. Sistem menolak gambar jika tomat tidak ditemukan.
    4. OpenCV melakukan segmentasi warna HSV.
    5. Sistem menghitung persentase warna.
    6. Sistem menentukan tingkat kematangan tomat.
    7. Hasil analisis ditampilkan.
    """)


# ==================================================
# 14. DETEKSI TOMAT
# ==================================================

elif menu == "Deteksi Tomat":

    st.markdown(
        '<div class="main-title">'
        'Deteksi Kematangan Tomat</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload foto dari galeri atau gunakan kamera '
        'untuk mendeteksi buah tomat.'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    sumber = st.radio(
        "PILIH SUMBER GAMBAR",
        [
            "📁 Upload Galeri",
            "📷 Kamera Langsung"
        ],
        horizontal=True,
        key="image_source"
    )

    uploaded_file = None

    if sumber == "📁 Upload Galeri":

        st.markdown("### 📁 Upload Foto dari Galeri")

        uploaded_file = st.file_uploader(
            "Pilih foto tomat dari perangkat",
            type=["jpg", "jpeg", "png"],
            key="tomato_gallery"
        )

    else:

        st.markdown("### 📷 Kamera Langsung")

        st.info(
            "Izinkan browser menggunakan kamera, "
            "arahkan kamera ke tomat, lalu ambil foto."
        )

        uploaded_file = st.camera_input(
            "Ambil Foto Tomat",
            key="tomato_camera"
        )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        signature = hashlib.md5(
            image_bytes
        ).hexdigest()

        if signature != st.session_state.image_signature:

            st.session_state.image_signature = signature
            st.session_state.result = None
            st.session_state.tomato_crop_rgb = None

        image = read_uploaded_image(uploaded_file)

        if image is None:

            st.error("Gambar tidak dapat dibaca.")

        else:

            rgb_image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            st.session_state.image_rgb = rgb_image

            if sumber == "📁 Upload Galeri":

                image_name = uploaded_file.name

            else:

                image_name = "Foto_Kamera_Tomat.jpg"

            st.session_state.image_name = image_name

            st.markdown("### Pratinjau Gambar")

            st.image(
                rgb_image,
                caption=image_name,
                use_container_width=True
            )

            if st.button(
                "🔍 MULAI DETEKSI",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Memeriksa objek tomat menggunakan YOLO..."
                    ):

                        model = load_tomato_model()

                        tomato_result = detect_tomato(
                            image,
                            model
                        )

                except Exception as error:

                    st.error(
                        f"Terjadi kesalahan pada model YOLO: {error}"
                    )

                    st.stop()

                # ----------------------------------
                # JIKA BUKAN TOMAT
                # ----------------------------------

                if not tomato_result["terdeteksi"]:

                    st.session_state.result = None
                    st.session_state.tomato_crop_rgb = None

                    st.error(
                        "❌ GAMBAR BUKAN TOMAT ATAU "
                        "OBJEK TOMAT TIDAK TERDETEKSI."
                    )

                    st.warning(
                        "Silakan masukkan foto buah tomat "
                        "dengan objek terlihat jelas."
                    )

                # ----------------------------------
                # JIKA TOMAT TERDETEKSI
                # ----------------------------------

                else:

                    st.success(
                        f"Tomat berhasil dikenali! "
                        f"Ditemukan {tomato_result['jumlah']} objek."
                    )

                    # Pilih kotak tomat terbesar
                    largest = max(
                        tomato_result["deteksi"],
                        key=lambda item: (
                            (item["kotak"][2] - item["kotak"][0])
                            *
                            (item["kotak"][3] - item["kotak"][1])
                        )
                    )

                    x1, y1, x2, y2 = largest["kotak"]

                    h, w = image.shape[:2]

                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(w, x2)
                    y2 = min(h, y2)

                    tomato_crop = image[y1:y2, x1:x2]

                    if tomato_crop.size == 0:

                        st.error(
                            "Objek tomat gagal dipotong."
                        )

                        st.stop()

                    tomato_crop_rgb = cv2.cvtColor(
                        tomato_crop,
                        cv2.COLOR_BGR2RGB
                    )

                    st.session_state.tomato_crop_rgb = (
                        tomato_crop_rgb
                    )

                    st.markdown("### Objek Tomat yang Dikenali")

                    st.image(
                        tomato_crop_rgb,
                        caption=(
                            f"Confidence YOLO: "
                            f"{largest['confidence']}%"
                        ),
                        use_container_width=True
                    )

                    # Analisis HSV pada area tomat
                    hsv_image = cv2.cvtColor(
                        tomato_crop,
                        cv2.COLOR_BGR2HSV
                    )

                    with st.spinner(
                        "Menganalisis warna kematangan tomat..."
                    ):

                        result = detect_ripeness(hsv_image)

                    total_pixels = sum(
                        cv2.countNonZero(result[key])
                        for key in [
                            "mask_hijau",
                            "mask_kuning_oranye",
                            "mask_merah"
                        ]
                    )

                    if total_pixels == 0:

                        st.session_state.result = None

                        st.error(
                            "Tomat ditemukan, tetapi warna "
                            "kematangannya tidak berhasil dianalisis."
                        )

                    else:

                        st.session_state.result = result

                        record = {
                            "Waktu": datetime.now().strftime(
                                "%d-%m-%Y %H:%M:%S"
                            ),
                            "Nama Gambar": image_name,
                            "Sumber": (
                                "Galeri"
                                if sumber == "📁 Upload Galeri"
                                else "Kamera"
                            ),
                            "Jumlah Tomat": tomato_result["jumlah"],
                            "Confidence YOLO": largest["confidence"],
                            "Hasil": result["hasil"],
                            "Hijau": result["persentase"]["hijau"],
                            "Kuning/Oranye": result["persentase"]["kuning_oranye"],
                            "Merah": result["persentase"]["merah"]
                        }

                        st.session_state.history.append(record)

                        st.success(
                            "Analisis kematangan berhasil!"
                        )

            show_detection_result(
                st.session_state.result
            )


    else:

        st.session_state.image_rgb = None
        st.session_state.image_name = None
        st.session_state.result = None
        st.session_state.image_signature = None
        st.session_state.tomato_crop_rgb = None

        if sumber == "📁 Upload Galeri":

            st.info(
                "Silakan pilih foto tomat dari galeri."
            )

        else:

            st.info(
                "Silakan ambil foto tomat menggunakan kamera."
            )


# ==================================================
# 15. IMAGE PROCESSING
# ==================================================

elif menu == "Image Processing":

    st.markdown(
        '<div class="main-title">Image Processing</div>',
        unsafe_allow_html=True
    )

    if st.session_state.image_rgb is None:

        st.warning(
            "Pilih gambar terlebih dahulu melalui menu Deteksi Tomat."
        )

    else:

        rgb = st.session_state.image_rgb

        image_bgr = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2BGR
        )

        gray = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2GRAY
        )

        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        edges = cv2.Canny(
            blurred,
            50,
            150
        )

        st.markdown("### Tahapan Pengolahan Citra")

        c1, c2 = st.columns(2)

        with c1:

            st.image(
                rgb,
                caption="1. Original Image",
                use_container_width=True
            )

        with c2:

            st.image(
                gray,
                caption="2. Grayscale",
                use_container_width=True
            )

        c3, c4 = st.columns(2)

        with c3:

            st.image(
                blurred,
                caption="3. Gaussian Blur",
                use_container_width=True
            )

        with c4:

            st.image(
                edges,
                caption="4. Canny Edge Detection",
                use_container_width=True
            )


# ==================================================
# 16. COLOR SEGMENTATION
# ==================================================

elif menu == "Color Segmentation":

    st.markdown(
        '<div class="main-title">Color Segmentation</div>',
        unsafe_allow_html=True
    )

    if st.session_state.tomato_crop_rgb is None:

        st.warning(
            "Lakukan deteksi tomat terlebih dahulu "
            "melalui menu Deteksi Tomat."
        )

    else:

        crop_rgb = st.session_state.tomato_crop_rgb

        crop_bgr = cv2.cvtColor(
            crop_rgb,
            cv2.COLOR_RGB2BGR
        )

        hsv = cv2.cvtColor(
            crop_bgr,
            cv2.COLOR_BGR2HSV
        )

        result = detect_ripeness(hsv)

        c1, c2, c3 = st.columns(3)

        with c1:

            st.image(
                result["mask_hijau"],
                caption="Mask Hijau",
                use_container_width=True
            )

        with c2:

            st.image(
                result["mask_kuning_oranye"],
                caption="Mask Kuning/Oranye",
                use_container_width=True
            )

        with c3:

            st.image(
                result["mask_merah"],
                caption="Mask Merah",
                use_container_width=True
            )

        st.markdown("### Persentase Segmentasi")

        st.bar_chart(result["persentase"])

        st.caption(
            "Putih menunjukkan piksel yang masuk ke "
            "rentang warna HSV, sedangkan hitam "
            "menunjukkan piksel di luar rentang."
        )


# ==================================================
# 17. COLOR HISTOGRAM
# ==================================================

elif menu == "Color Histogram":

    st.markdown(
        '<div class="main-title">Color Histogram</div>',
        unsafe_allow_html=True
    )

    if st.session_state.tomato_crop_rgb is None:

        st.warning(
            "Lakukan deteksi tomat terlebih dahulu."
        )

    else:

        rgb = st.session_state.tomato_crop_rgb

        red_hist = cv2.calcHist(
            [rgb], [0], None, [256], [0, 256]
        ).flatten()

        green_hist = cv2.calcHist(
            [rgb], [1], None, [256], [0, 256]
        ).flatten()

        blue_hist = cv2.calcHist(
            [rgb], [2], None, [256], [0, 256]
        ).flatten()

        histogram_data = pd.DataFrame({
            "Merah": red_hist,
            "Hijau": green_hist,
            "Biru": blue_hist
        })

        st.markdown("### RGB Color Histogram")

        st.line_chart(histogram_data)

        st.caption(
            "Histogram dihitung dari area objek tomat "
            "yang dipotong oleh YOLO."
        )


# ==================================================
# 18. RIWAYAT ANALISIS
# ==================================================

elif menu == "Riwayat Analisis":

    st.markdown(
        '<div class="main-title">Riwayat Analisis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Daftar gambar tomat yang telah dianalisis "
        "selama sesi aplikasi berlangsung."
    )

    if len(st.session_state.history) == 0:

        st.info("Belum ada riwayat analisis.")

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.metric(
            "Total gambar dianalisis",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Riwayat CSV",
            data=csv,
            file_name="riwayat_analisis_tomat.csv",
            mime="text/csv"
        )

        if st.button("Hapus Riwayat Analisis"):

            st.session_state.history = []

            st.rerun()


# ==================================================
# 19. FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    "<center style='color:#718078;'>"
    "Tomato Vision Lab | Computer Vision Project"
    "</center>",
    unsafe_allow_html=True
)
