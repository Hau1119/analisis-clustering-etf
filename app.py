import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import io
from pathlib import Path

# ==========================================
# KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Clustering ETF - K-Means",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_DIR / "kmeans_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    fitur = joblib.load(MODEL_DIR / "fitur.pkl")

    return model, scaler, fitur


kmeans_model, scaler, fitur = load_model()

# ==========================================
# MEMUAT DATASET
# ==========================================

@st.cache_data
def load_dataset():
    daftar_etf = ["spy", "qqq", "voo", "iwm", "vti"]
    daftar_data = {}

    tanggal_awal = pd.Timestamp("2021-04-01")
    tanggal_akhir = pd.Timestamp("2026-10-22")

    for etf in daftar_etf:
        file_path = BASE_DIR / "dataset" / f"{etf.upper()}.xlsx"
        df = pd.read_excel(file_path)

        df["Date"] = pd.to_datetime(df["Date"])

        df = df[
            (df["Date"] >= tanggal_awal) &
            (df["Date"] < tanggal_akhir + pd.Timedelta(days=1))
        ].copy()

        df["ETF"] = etf.upper()
        daftar_data[etf.upper()] = df

    data_gabungan = pd.concat(
        daftar_data.values(),
        ignore_index=True
    )

    return data_gabungan


# ==========================================
# SIDEBAR NAVIGASI
# ==========================================

st.sidebar.title("📊 Clustering ETF")
st.sidebar.caption("Analisis Exchange Traded Fund")

st.sidebar.divider()

halaman = st.sidebar.radio(
    "Menu Navigasi",
    [
        "Beranda",
        "Hasil Clustering",
        "Prediksi Manual",
        "Upload File"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Analisis Clustering Exchange Traded Fund "
    "Menggunakan Algoritma K-Means"
)

st.sidebar.caption("© 2026")

# ==========================================
# HALAMAN BERANDA
# ==========================================


if halaman == "Beranda":

    st.title("📊 Analisis Clustering ETF")
    st.subheader("Menggunakan Algoritma K-Means")

    st.markdown(
        """
        Selamat datang di aplikasi analisis clustering
        **Exchange Traded Fund (ETF)**.

        Aplikasi ini digunakan untuk mengelompokkan data ETF
        menggunakan algoritma **K-Means** serta memprediksi
        cluster dari data ETF baru.
        """
    )

    st.divider()

    st.subheader("Informasi Model")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Jumlah Cluster", "2")

    with col2:
        st.metric("Jumlah Fitur", "5")

    with col3:
        st.metric("Algoritma", "K-Means")

    st.success("Model K-Means berhasil dimuat!")

    st.caption(
        "Fitur yang digunakan: Open, High, Low, Close, Volume"
    )

    st.divider()

    st.subheader("Informasi Penelitian")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            **Objek Penelitian**

            Exchange Traded Fund (ETF)

            **Data ETF**

            SPY, QQQ, VOO, IWM, dan VTI
            """
        )

    with col2:
        st.markdown(
            """
            **Periode Penelitian**

            1 April 2021 – 22 Oktober 2026

            **Metode Pengelompokan**

            K-Means Clustering
            """
        )

    st.divider()

    st.info(
        "Gunakan menu navigasi di sebelah kiri untuk mengakses "
        "hasil clustering dan fitur prediksi."
    )


    st.divider()

    st.subheader("Informasi Model")

    col1, col2, col3 = st.columns(3)

    col1.metric("Jumlah Cluster", kmeans_model.n_clusters)
    col2.metric("Jumlah Fitur", len(fitur))
    col3.metric("Algoritma", "K-Means")

    st.success("Model K-Means berhasil dimuat!")

    st.write("Fitur yang digunakan:", ", ".join(fitur))

    st.divider()

    st.subheader("Informasi Penelitian")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Objek Penelitian**")
        st.write("Exchange Traded Fund (ETF)")

        st.write("**Data ETF**")
        st.write("SPY, QQQ, VOO, IWM, dan VTI")

    with col2:
        st.write("**Periode Penelitian**")
        st.write("1 April 2021 – 22 Oktober 2026")

        st.write("**Metode Pengelompokan**")
        st.write("K-Means Clustering")

    st.info(
        "Gunakan menu navigasi di sebelah kiri "
        "untuk mengakses hasil clustering dan fitur prediksi."
    )


# ==========================================
# HALAMAN HASIL CLUSTERING
# ==========================================


elif halaman == "Hasil Clustering":

    st.title("Hasil Clustering Data ETF")

    st.write(
        "Halaman ini menampilkan hasil pengelompokan data "
        "ETF menggunakan algoritma K-Means."
    )

    # Memuat dataset
    data = load_dataset()

    # Normalisasi dan prediksi menggunakan model tersimpan
    X_data = scaler.transform(data[fitur])
    data["Cluster"] = kmeans_model.predict(X_data)

    st.divider()

    # 1. Pemeriksaan Data
    st.subheader("1. Pemeriksaan Data")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Jumlah Data Setiap ETF**")
        jumlah_per_etf = (
            data.groupby("ETF")
            .size()
            .reset_index(name="Jumlah Data")
        )
        st.table(jumlah_per_etf)

    with col2:
        st.write("**Informasi Tanggal Penelitian**")
        st.metric(
            "Jumlah Tanggal Unik",
            f"{data['Date'].nunique():,}"
        )
        st.write(
            "Periode: 1 April 2021 – 22 Oktober 2026"
        )

    st.divider()

    # 2. Ringkasan Hasil Clustering
    st.subheader("2. Ringkasan Hasil Clustering")

    jumlah_cluster = (
        data["Cluster"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    total_data = len(data)

    persentase_cluster_0 = (
        jumlah_cluster[0] / total_data * 100
    )

    persentase_cluster_1 = (
        jumlah_cluster[1] / total_data * 100
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Data ETF",
        f"{total_data:,}"
    )

    col2.metric(
        "Cluster 0",
        f"{jumlah_cluster[0]:,}",
        f"{persentase_cluster_0:.1f}%"
    )

    col3.metric(
        "Cluster 1",
        f"{jumlah_cluster[1]:,}",
        f"{persentase_cluster_1:.1f}%"
    )

    
    st.divider()

    # 3. Evaluasi Kualitas Clustering
    st.subheader("3. Evaluasi Kualitas Clustering")

    col1, col2 = st.columns(2)

    col1.metric(
        "Silhouette Score",
        "0.5538"
    )

    col2.metric(
        "Jumlah Cluster Optimal",
        "K = 2"
    )

    st.info(
        "Nilai Silhouette Score sebesar 0,5538 menunjukkan "
        "bahwa hasil clustering memiliki kualitas pemisahan "
        "cluster yang cukup baik. Nilai ini menunjukkan "
        "adanya struktur pengelompokan yang cukup jelas "
        "pada data ETF."
    )

    st.divider()

    # 4. Visualisasi Distribusi Cluster
    st.subheader("4. Visualisasi Distribusi Cluster")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Diagram Lingkaran**")

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.pie(
            jumlah_cluster.values,
            labels=["Cluster 0", "Cluster 1"],
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("Persentase Distribusi Cluster")
        ax.axis("equal")

        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.write("**Diagram Batang**")

        distribusi = pd.DataFrame({
            "Jumlah Data": jumlah_cluster
        })

        distribusi.index = [
            "Cluster 0",
            "Cluster 1"
        ]

        st.bar_chart(distribusi)

    st.divider()

    # 5. Distribusi Cluster Berdasarkan ETF
    st.subheader("5. Distribusi Cluster Setiap ETF")

    tabel_distribusi = pd.crosstab(
        data["ETF"],
        data["Cluster"]
    ).reindex(columns=[0, 1], fill_value=0)

    tabel_distribusi.columns = [
        "Cluster 0",
        "Cluster 1"
    ]

    st.write("**Tabel Distribusi Cluster**")

    st.dataframe(
        tabel_distribusi,
        use_container_width=True
    )

    st.write("**Diagram Batang Distribusi Setiap ETF**")

    st.bar_chart(tabel_distribusi)

    st.divider()

    # 6. Data Hasil Clustering
    st.subheader("6. Data ETF dan Hasil Clustering")

    st.write(
        "Berikut merupakan data ETF yang telah "
        "dikelompokkan berdasarkan hasil prediksi K-Means."
    )

    st.dataframe(
        data,
        use_container_width=True,
        height=450
    )




# ==========================================
# HALAMAN PREDIKSI MANUAL
# ==========================================


elif halaman == "Prediksi Manual":

    st.title("Prediksi Cluster Data ETF Baru")

    st.write(
        """
        Halaman ini digunakan untuk memprediksi cluster
        dari data ETF baru berdasarkan lima fitur OHLCV
        menggunakan model K-Means yang telah dilatih.
        """
    )

    st.info(
        "Masukkan nilai Open, High, Low, Close, dan Volume "
        "untuk memperoleh hasil prediksi cluster."
    )

    st.divider()

    st.subheader("Input Data OHLCV")

    with st.form("form_prediksi"):

        col1, col2 = st.columns(2)

        with col1:
            nilai_open = st.number_input(
                "Open",
                min_value=0.000001,
                value=100.0,
                format="%.4f"
            )

            nilai_high = st.number_input(
                "High",
                min_value=0.000001,
                value=105.0,
                format="%.4f"
            )

            nilai_low = st.number_input(
                "Low",
                min_value=0.000001,
                value=98.0,
                format="%.4f"
            )

        with col2:
            nilai_close = st.number_input(
                "Close",
                min_value=0.000001,
                value=103.0,
                format="%.4f"
            )

            nilai_volume = st.number_input(
                "Volume",
                min_value=0.0,
                value=1000000.0,
                format="%.0f"
            )

        tombol_prediksi = st.form_submit_button(
            "Prediksi Cluster",
            use_container_width=True
        )

    if tombol_prediksi:

        if nilai_high < max(nilai_open, nilai_close, nilai_low):
            st.error(
                "Nilai High tidak boleh lebih rendah "
                "dari nilai OHLC lainnya."
            )

        elif nilai_low > min(nilai_open, nilai_close, nilai_high):
            st.error(
                "Nilai Low tidak boleh lebih tinggi "
                "dari nilai OHLC lainnya."
            )

        else:
            data_baru = pd.DataFrame(
                [[
                    nilai_open,
                    nilai_high,
                    nilai_low,
                    nilai_close,
                    nilai_volume
                ]],
                columns=fitur
            )

            # Normalisasi menggunakan scaler yang telah dilatih
            data_baru_normalisasi = scaler.transform(data_baru)

            # Prediksi menggunakan model K-Means yang telah dilatih
            hasil_prediksi = kmeans_model.predict(
                data_baru_normalisasi
            )

            cluster = int(hasil_prediksi[0])

            st.divider()

            st.subheader("Hasil Prediksi")

            st.success("Prediksi berhasil dilakukan!")

            st.metric(
                "Cluster Data ETF",
                f"Cluster {cluster}"
            )

            st.write("**Data ETF yang Diprediksi**")

            st.dataframe(
                data_baru,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Hasil prediksi diperoleh melalui proses "
                "normalisasi menggunakan scaler yang telah "
                "dilatih dan pengelompokan menggunakan model K-Means."
            )



# ==========================================
# HALAMAN UPLOAD FILE
# ==========================================


elif halaman == "Upload File":

    st.title("Prediksi Cluster Melalui File")

    st.write(
        """
        Unggah file Excel atau CSV yang berisi data ETF baru
        untuk memprediksi cluster setiap baris data
        menggunakan algoritma K-Means.
        """
    )

    st.info(
        "File harus memiliki lima kolom fitur: "
        "Open, High, Low, Close, dan Volume. "
        "Seluruh nilai harus berupa angka dan tidak negatif."
    )

    st.divider()

    st.subheader("Unggah Data ETF")

    file_upload = st.file_uploader(
        "Pilih file Excel atau CSV",
        type=["xlsx", "csv"]
    )

    if file_upload is not None:

        try:
            # Membaca file
            if file_upload.name.lower().endswith(".csv"):
                data_upload = pd.read_csv(file_upload)
            else:
                data_upload = pd.read_excel(file_upload)

            st.subheader("Informasi Data yang Diunggah")

            col1, col2 = st.columns(2)

            col1.metric(
                "Jumlah Baris Data",
                f"{len(data_upload):,}"
            )

            col2.metric(
                "Jumlah Kolom",
                f"{len(data_upload.columns):,}"
            )

            # Memeriksa kolom wajib
            kolom_wajib = fitur

            kolom_hilang = [
                kolom for kolom in kolom_wajib
                if kolom not in data_upload.columns
            ]

            if len(data_upload) == 0:

                st.error("File yang diunggah tidak memiliki data.")

            elif kolom_hilang:

                st.error(
                    "Kolom berikut tidak ditemukan: "
                    + ", ".join(kolom_hilang)
                )

            else:

                X_upload = data_upload[fitur].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if X_upload.isnull().any().any():

                    st.error(
                        "File mengandung nilai kosong atau "
                        "nilai non-numerik pada fitur OHLCV."
                    )

                elif not (X_upload >= 0).all().all():

                    st.error(
                        "Nilai fitur OHLCV tidak boleh negatif."
                    )

                else:

                    # Memvalidasi hubungan nilai OHLC
                    valid_ohlc = (
                        (X_upload["High"] >= X_upload["Open"]) &
                        (X_upload["High"] >= X_upload["Close"]) &
                        (X_upload["High"] >= X_upload["Low"]) &
                        (X_upload["Low"] <= X_upload["Open"]) &
                        (X_upload["Low"] <= X_upload["Close"])
                    )

                    if not valid_ohlc.all():

                        st.error(
                            "Terdapat baris dengan hubungan "
                            "nilai High dan Low yang tidak valid."
                        )

                    else:

                        # Normalisasi menggunakan scaler tersimpan
                        X_upload_normalisasi = scaler.transform(
                            X_upload
                        )

                        # Prediksi menggunakan model tersimpan
                        hasil_cluster = kmeans_model.predict(
                            X_upload_normalisasi
                        )

                        data_hasil_upload = data_upload.copy()
                        data_hasil_upload["Cluster"] = hasil_cluster

                        st.success(
                            "Prediksi cluster berhasil dilakukan!"
                        )

                        st.divider()

                        # Ringkasan hasil prediksi
                        st.subheader("Ringkasan Hasil Prediksi")

                        jumlah_cluster_upload = [
                            (hasil_cluster == 0).sum(),
                            (hasil_cluster == 1).sum()
                        ]

                        total_upload = len(data_hasil_upload)

                        persentase_0 = (
                            jumlah_cluster_upload[0]
                            / total_upload * 100
                        )

                        persentase_1 = (
                            jumlah_cluster_upload[1]
                            / total_upload * 100
                        )

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Total Data",
                            f"{total_upload:,}"
                        )

                        col2.metric(
                            "Cluster 0",
                            f"{jumlah_cluster_upload[0]:,}",
                            f"{persentase_0:.1f}%"
                        )

                        col3.metric(
                            "Cluster 1",
                            f"{jumlah_cluster_upload[1]:,}",
                            f"{persentase_1:.1f}%"
                        )

                        st.divider()

                        # Visualisasi distribusi
                        st.subheader(
                            "Visualisasi Distribusi Cluster"
                        )

                        fig, ax = plt.subplots(figsize=(6, 4))

                        ax.pie(
                            jumlah_cluster_upload,
                            labels=["Cluster 0", "Cluster 1"],
                            autopct="%1.1f%%",
                            startangle=90
                        )

                        ax.set_title(
                            "Persentase Distribusi Data Baru"
                        )

                        ax.axis("equal")

                        st.pyplot(fig)
                        plt.close(fig)

                        st.divider()

                        # Hasil prediksi
                        st.subheader(
                            "Hasil Clustering Data Baru"
                        )

                        st.write(
                            "Berikut hasil prediksi setiap data ETF:"
                        )

                        st.dataframe(
                            data_hasil_upload.head(10),
                            use_container_width=True,
                            hide_index=True
                        )

                        if total_upload > 10:
                            st.caption(
                                f"Menampilkan 10 dari "
                                f"{total_upload:,} data. "
                                "Unduh file CSV untuk melihat "
                                "seluruh hasil prediksi."
                            )

                        st.divider()

                        
                        # Unduh hasil prediksi
                        st.subheader("Unduh Hasil Prediksi")

                        # Format Excel
                        output_excel = io.BytesIO()

                        with pd.ExcelWriter(
                            output_excel,
                            engine="openpyxl"
                        ) as writer:
                            data_hasil_upload.to_excel(
                                writer,
                                index=False,
                                sheet_name="Hasil Clustering"
                            )

                        st.download_button(
                            label="Unduh Hasil Prediksi (Excel)",
                            data=output_excel.getvalue(),
                            file_name="hasil_prediksi_etf.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True
                        )

                        # Format CSV
                        file_csv = data_hasil_upload.to_csv(
                            index=False
                        ).encode("utf-8-sig")

                        st.download_button(
                            label="Unduh Hasil Prediksi (CSV)",
                            data=file_csv,
                            file_name="hasil_prediksi_etf.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan saat membaca file: {e}"
            )


