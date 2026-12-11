
import os
import json
import ast
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# =========================================================
# GNSS SENTINEL - YAPAY ZEKA DESTEKLİ GNSS GÜVENLİK MERKEZİ
# =========================================================

st.set_page_config(
    page_title="GNSS SENTINEL | Security Center",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# TASARIM
# ---------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #142b45 0%, transparent 35%),
        linear-gradient(135deg, #050b16 0%, #0b1424 55%, #101827 100%);
    color: #e5edf7;
}

header[data-testid="stHeader"] {
    background: transparent;
}

section[data-testid="stSidebar"] {
    background: #091321;
    border-right: 1px solid #1e344d;
}

section[data-testid="stSidebar"] * {
    color: #dce8f5;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: 2px;
    color: #f0f8ff;
    margin-bottom: 4px;
}

.main-subtitle {
    color: #8ca8c4;
    font-size: 14px;
    letter-spacing: 2px;
}

.header-card {
    background: linear-gradient(120deg, #10243b, #111c30, #251526);
    border: 1px solid #29445e;
    border-radius: 18px;
    padding: 28px;
    margin-bottom: 24px;
    box-shadow: 0 8px 35px rgba(0,0,0,0.25);
}

.section-card {
    background: linear-gradient(145deg, #101e30, #0c1727);
    border: 1px solid #243b53;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 16px;
}

.status-text {
    color: #55e6c1;
    font-weight: 700;
}

.info-text {
    color: #91a9c3;
    font-size: 13px;
}

div[data-testid="stMetric"] {
    background: #101e30;
    border: 1px solid #263f58;
    padding: 17px;
    border-radius: 13px;
}

div[data-testid="stMetricLabel"] {
    color: #9ab1ca;
}

div[data-testid="stMetricValue"] {
    color: #e9f7ff;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #087eaa, #0e9fbd);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: 800;
    letter-spacing: 1px;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #0b9ac7, #16bfd5);
    color: white;
    border: none;
}

.stDownloadButton > button {
    background: #142b42;
    color: #65d9ee;
    border: 1px solid #28627b;
    border-radius: 9px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #263f58;
    border-radius: 10px;
}

hr {
    border-color: #263b52;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# MODEL DOSYASINI BUL VE YÜKLE
# ---------------------------------------------------------

MODEL_ADI = "gnss_sinif_agirlikli_model.pkl"

OLASI_YOLLAR = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_ADI),
    "/content/drive/MyDrive/GNSS_Yunnan_Islenmis/" + MODEL_ADI
]

MODEL_YOLU = next(
    (yol for yol in OLASI_YOLLAR if os.path.exists(yol)),
    None
)


@st.cache_resource
def model_yukle(model_yolu):
    return joblib.load(model_yolu)


# ---------------------------------------------------------
# SİNYAL LİSTELERİNİ SAYISAL VERİYE DÖNÜŞTÜR
# ---------------------------------------------------------

def sinyal_coz(deger):

    if deger is None:
        return np.array([], dtype=float)

    if isinstance(deger, str):

        metin = deger.strip()

        if not metin or metin.lower() in ["nan", "none", "null"]:
            return np.array([], dtype=float)

        try:
            deger = json.loads(metin)
        except Exception:
            try:
                deger = ast.literal_eval(metin)
            except Exception:
                deger = [deger]

    try:
        dizi = np.asarray(deger, dtype=object).ravel()
    except Exception:
        return np.array([], dtype=float)

    sayilar = []

    for eleman in dizi:
        try:
            sayi = float(eleman)

            if np.isfinite(sayi) and sayi != 0:
                sayilar.append(sayi)

        except Exception:
            continue

    return np.asarray(sayilar, dtype=float)


# ---------------------------------------------------------
# HAM CSV DOSYASINDAN 363 ÖZELLİK ÜRET
# ---------------------------------------------------------

def ozellik_uret(veri, ozellik_isimleri):

    son_ekler = (
        "_mean",
        "_std",
        "_min",
        "_max",
        "_count"
    )

    sinyal_sutunlari = []

    for isim in ozellik_isimleri:

        for son_ek in son_ekler:

            if isim.endswith(son_ek):

                kaynak = isim[:-len(son_ek)]

                if kaynak not in sinyal_sutunlari:
                    sinyal_sutunlari.append(kaynak)

                break

    kalite_sutunlari = [
        isim for isim in ozellik_isimleri
        if not any(isim.endswith(s) for s in son_ekler)
    ]

    gerekli_sutunlar = sinyal_sutunlari + kalite_sutunlari

    eksik = [
        sutun for sutun in gerekli_sutunlar
        if sutun not in veri.columns
    ]

    if eksik:
        raise ValueError(
            "CSV dosyasında gerekli sütunlar bulunamadı: "
            + ", ".join(eksik[:15])
        )

    sutun_indeksleri = {
        sutun: veri.columns.get_loc(sutun)
        for sutun in gerekli_sutunlar
    }

    ozellik_satirlari = []

    ilerleme = st.progress(0, text="363 özellik hesaplanıyor...")

    toplam = len(veri)

    for satir_no, satir in enumerate(
        veri.itertuples(index=False, name=None)
    ):

        satir_ozellikleri = {}

        for sutun in sinyal_sutunlari:

            degerler = sinyal_coz(
                satir[sutun_indeksleri[sutun]]
            )

            if len(degerler) > 0:

                satir_ozellikleri[sutun + "_mean"] = float(
                    np.mean(degerler)
                )

                satir_ozellikleri[sutun + "_std"] = float(
                    np.std(degerler)
                )

                satir_ozellikleri[sutun + "_min"] = float(
                    np.min(degerler)
                )

                satir_ozellikleri[sutun + "_max"] = float(
                    np.max(degerler)
                )

                satir_ozellikleri[sutun + "_count"] = int(
                    len(degerler)
                )

            else:

                satir_ozellikleri[sutun + "_mean"] = np.nan
                satir_ozellikleri[sutun + "_std"] = np.nan
                satir_ozellikleri[sutun + "_min"] = np.nan
                satir_ozellikleri[sutun + "_max"] = np.nan
                satir_ozellikleri[sutun + "_count"] = 0

        for sutun in kalite_sutunlari:

            deger = satir[sutun_indeksleri[sutun]]

            try:
                sayisal = pd.to_numeric(
                    deger,
                    errors="coerce"
                )

                satir_ozellikleri[sutun] = float(sayisal)

            except Exception:
                satir_ozellikleri[sutun] = np.nan

        ozellik_satirlari.append([
            satir_ozellikleri.get(isim, np.nan)
            for isim in ozellik_isimleri
        ])

        if (satir_no + 1) % 100 == 0 or satir_no + 1 == toplam:

            ilerleme.progress(
                (satir_no + 1) / toplam,
                text=f"Özellik çıkarımı: {satir_no + 1:,}/{toplam:,}"
            )

    ilerleme.empty()

    X = pd.DataFrame(
        ozellik_satirlari,
        columns=ozellik_isimleri
    )

    X = X.replace([np.inf, -np.inf], np.nan)

    return X


# ---------------------------------------------------------
# ÜST BAŞLIK
# ---------------------------------------------------------

st.markdown("""
<div class="header-card">
    <div class="main-title">🛰️ GNSS SENTINEL</div>
    <div class="main-subtitle">
        AI-POWERED GNSS SECURITY & INTERFERENCE DETECTION CENTER
    </div>
    <br>
    <span class="status-text">● SYSTEM ONLINE</span>
    <span class="info-text">
        &nbsp; | &nbsp; XGBoost Classification Engine
        &nbsp; | &nbsp; 363 FEATURE ARCHITECTURE
    </span>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# YAN PANEL
# ---------------------------------------------------------

st.sidebar.markdown("## 🛰️ GNSS SENTINEL")
st.sidebar.caption("SECURITY OPERATIONS CENTER")

st.sidebar.markdown("---")

st.sidebar.markdown("### ⚙️ Sistem Bilgileri")
st.sidebar.write("**Model:** XGBoost")
st.sidebar.write("**Sınıf sayısı:** 3")
st.sidebar.write("**Özellik sayısı:** 363")

if MODEL_YOLU:
    st.sidebar.success("Model dosyası bulundu")
else:
    st.sidebar.error("Model dosyası bulunamadı")

st.sidebar.markdown("---")

st.sidebar.markdown("### 🎯 Tespit Edilen Sınıflar")
st.sidebar.write("🟢 Normal")
st.sidebar.write("🔴 Spoofing")
st.sidebar.write("🟠 Jamming")

st.sidebar.markdown("---")
st.sidebar.caption("GNSS SENTINEL | Experimental Research System")


# ---------------------------------------------------------
# MODELİ YÜKLE
# ---------------------------------------------------------

if MODEL_YOLU is None:

    st.error(
        "Model dosyası bulunamadı. "
        "gnss_sinif_agirlikli_model.pkl dosyasını "
        "app.py ile aynı klasöre yerleştirin."
    )

    st.stop()

try:
    paket = model_yukle(MODEL_YOLU)

    model = paket["model"]
    imputer = paket["imputer"]
    feature_names = list(paket["feature_names"])
    sinif_isimleri = list(paket["classes"])

except Exception as hata:

    st.error(f"Model yüklenemedi: {hata}")
    st.stop()


# ---------------------------------------------------------
# ANA PANEL
# ---------------------------------------------------------

st.markdown("## 📡 GNSS Veri Analiz Paneli")

st.markdown("""
<div class="info-text">
CSV formatındaki GNSS gözlem verinizi yükleyerek
Normal, Spoofing ve Jamming sınıflandırması yapabilirsiniz.
</div>
""", unsafe_allow_html=True)

st.markdown("")

yuklenen_dosya = st.file_uploader(
    "📂 GNSS CSV Veri Dosyasını Yükleyin",
    type=["csv"],
    help="Modelin beklediği ham GNSS sinyal ve kalite sütunlarını içeren CSV dosyası."
)


# ---------------------------------------------------------
# ANALİZİ BAŞLAT
# ---------------------------------------------------------

if yuklenen_dosya is not None:

    st.markdown("---")

    st.markdown("### 📁 Dosya Bilgileri")

    st.write("Dosya adı:", yuklenen_dosya.name)

    try:

        ham_veri = pd.read_csv(yuklenen_dosya)

        st.write(f"Kayıt sayısı: **{len(ham_veri):,}**")
        st.write(f"Sütun sayısı: **{len(ham_veri.columns)}**")

        with st.expander("Yüklenen verinin ilk 5 satırını göster"):

            st.dataframe(
                ham_veri.head(),
                use_container_width=True
            )

        if st.button("🚀 GNSS ANALİZİNİ BAŞLAT"):

            try:

                with st.spinner(
                    "GNSS verileri analiz ediliyor..."
                ):

                    X = ozellik_uret(
                        ham_veri,
                        feature_names
                    )

                    X_donusturulmus = imputer.transform(X)

                    tahminler = model.predict(
                        X_donusturulmus
                    )

                    olasiliklar = None

                    if hasattr(model, "predict_proba"):

                        olasiliklar = model.predict_proba(
                            X_donusturulmus
                        )

                # Sınıf kodlarını isimlere dönüştür

                def sinif_adi(kod):

                    try:

                        indeks = int(kod)

                        if 0 <= indeks < len(sinif_isimleri):
                            return str(sinif_isimleri[indeks])

                    except Exception:
                        pass

                    return str(kod)

                tahmin_isimleri = [
                    sinif_adi(kod)
                    for kod in tahminler
                ]

                sonuc = pd.DataFrame({

                    "Kayıt No": np.arange(
                        1,
                        len(tahminler) + 1
                    ),

                    "Tahmin": tahmin_isimleri

                })

                if olasiliklar is not None:

                    sonuc["Güven Skoru (%)"] = (
                        np.max(olasiliklar, axis=1) * 100
                    ).round(2)

                st.session_state["gnss_sonuc"] = sonuc

                st.session_state["gnss_sayilar"] = (
                    pd.Series(tahmin_isimleri)
                    .value_counts()
                    .to_dict()
                )

                st.success("Analiz başarıyla tamamlandı!")

            except Exception as hata:

                st.error(f"Analiz sırasında hata oluştu: {hata}")


# ---------------------------------------------------------
    except Exception as hata:
        st.error(f"CSV dosyası okunamadı: {hata}")


# ---------------------------------------------------------
# SONUÇLARI GÖSTER
# ---------------------------------------------------------

if "gnss_sonuc" in st.session_state:

    sonuc = st.session_state["gnss_sonuc"]
    sayilar = st.session_state["gnss_sayilar"]

    st.markdown("---")
    st.markdown("## 📊 Analiz Sonuçları")

    toplam = len(sonuc)

    normal = sayilar.get("Normal", 0)
    spoofing = sayilar.get("Spoofing", 0)
    jamming = sayilar.get("Jamming", 0)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Toplam Kayıt", f"{toplam:,}")
    col2.metric("🟢 Normal", f"{normal:,}")
    col3.metric("🔴 Spoofing", f"{spoofing:,}")
    col4.metric("🟠 Jamming", f"{jamming:,}")

    st.markdown("### 📈 Sınıf Dağılımı")

    grafik = pd.DataFrame({
        "Kayıt Sayısı": {
            "Normal": normal,
            "Spoofing": spoofing,
            "Jamming": jamming
        }
    })

    st.bar_chart(grafik)

    st.markdown("### 🔍 Tahmin Detayları")

    st.dataframe(
        sonuc,
        use_container_width=True,
        height=400
    )

    csv_sonuc = sonuc.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="⬇️ Analiz Sonuçlarını CSV Olarak İndir",
        data=csv_sonuc,
        file_name="gnss_sentinel_analiz_sonuclari.csv",
        mime="text/csv"
    )

    st.markdown("---")

    st.warning(
        "Bu uygulama deneysel bir araştırma ve karar destek aracıdır. "
        "Model tahminleri tek başına gerçek bir Spoofing veya Jamming "
        "olayının kanıtı olarak değerlendirilmemelidir."
    )

else:

    st.info(
        "Analize başlamak için GNSS CSV dosyanızı yükleyin "
        "ve analiz düğmesine basın."
    )


# ---------------------------------------------------------
# ALT BİLGİ
# ---------------------------------------------------------

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#7189a3; font-size:12px;">
    GNSS SENTINEL | AI-POWERED GNSS SECURITY SYSTEM<br>
    Experimental Research & Decision Support Platform
</div>
""", unsafe_allow_html=True)
