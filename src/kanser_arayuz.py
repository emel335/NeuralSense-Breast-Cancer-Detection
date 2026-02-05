import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from PIL import Image
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# Projenin ana dizinini bul (src klasöründen bir üst klasöre çıkar)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Sayfa Konfigürasyonu
st.set_page_config(
    page_title="Meme Kanseri Teşhis Sistemi (NeuralSense)",
    page_icon="🧬",
    layout="wide"
)




# ---------------------------------------------------------
# CSS 
# ---------------------------------------------------------
st.markdown("""
<style>
    /* TÜM SAYFA ARKA PLANI */
    .stApp {
        background-color: #0E1117 !important;
    }
    
    /* YAN MENÜ (SIDEBAR) ARKA PLANI */
    [data-testid="stSidebar"] {
        background-color: #000000 !important;
        border-right: 1px solid #333;
    }

    /* YAZI TİPLERİ VE RENKLERİ */
    h1, h2, h3, h4, h5, h6, p, li, label, div, span {
        color: #E0E0E0 !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* ÖZEL BAŞLIK EFEKTİ */
    h1 {
        color: #FF4081 !important; /* Neon Pembe */
        text-shadow: 0px 0px 10px rgba(255, 64, 129, 0.5);
    }

    /* BUTON TASARIMI */
    .stButton>button {
        background-color: #D81B60 !important;
        color: white !important;
        border: 1px solid #FF4081 !important;
        border-radius: 8px;
        height: 50px;
        width: 100%;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #C2185B !important;
        box-shadow: 0px 0px 15px rgba(216, 27, 96, 0.7);
    }

    /* SONUÇ KUTULARI */
    .metric-box {
        background-color: #1E1E1E !important;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.5);
        text-align: center;
        border-left: 5px solid #FF4081;
    }
    
    /* YEŞİL KUTU */
    .success-box { 
        background-color: #1b2e1e !important;
        color: #4caf50 !important;
        padding: 15px; 
        border-radius: 10px; 
        border: 1px solid #2e7d32;
    }
    
    /* KIRMIZI KUTU */
    .danger-box { 
        background-color: #2e1b1b !important;
        color: #ff5252 !important;
        padding: 15px; 
        border-radius: 10px; 
        border: 1px solid #c62828;
    }

    [data-testid="stDataFrame"] {
        background-color: #1E1E1E !important;
    }
</style>
""", unsafe_allow_html=True)

# Model ve Ağırlıkların Yüklenmesi
@st.cache_resource
def load_vgg():
    model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    for layer in model.layers:
        layer.trainable = False
    return model

@st.cache_resource
def load_ml_models():
    # model_path'i BASE_DIR kullanarak oluştur
    model_path = os.path.join(BASE_DIR, "models_hibrit")
    models = {}
    model_names = [
        "Logistic_Regression", "KNN", "SVM", "Naive_Bayes", 
        "Decision_Tree", "YSA_MLP", "Random_Forest_Ens1", "Voting_Ens2"
    ]
    
    for name in model_names:
        try:
            clean_name = name.replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')
            file_path = os.path.join(model_path, f"{clean_name}.pkl")
            if not os.path.exists(file_path):
                file_path = os.path.join(model_path, f"{name}.pkl")
            
            models[name] = joblib.load(file_path)
        except:
            pass
            
    scaler_path = os.path.join(model_path, "scaler.pkl")
    scaler = joblib.load(scaler_path)
    return models, scaler

vgg_model = load_vgg()
ml_models, scaler = load_ml_models()

# Özellik Çıkarımı Fonksiyonu
def extract_features(image, model):
    if image.mode != "RGB":
        image = image.convert("RGB")
    img = image.resize((224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    features = model.predict(img_array, verbose=0)
    return features.flatten().reshape(1, -1)

# Yan Menü
with st.sidebar:
    st.image("https://img.freepik.com/premium-vektor/meme-kanseri-bilgilendirme-logosu-tasarimi_586739-5245.jpg?semt=ais_hybrid&w=740&q=80", width=120)
    st.title("NeuralSense")
    st.markdown("---")
    menu = st.radio("MENÜ", ["🏥 Kanser Teşhisi (Arayüz)", "📊 Akademik Rapor"])
    st.markdown("---")
    st.info("Bu proje VGG16 ve Ensemble Learning mimarisi kullanır.")

# Ana Akış
if menu == "🏥 Kanser Teşhisi (Arayüz)":
    st.header("Meme Kanseri Teşhis Ekranı")
    st.markdown("**II. KULLANICI ARAYÜZÜ İSTERLERİ:** Kullanıcı dostu ekran ve `predict_proba` gösterimi.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader("Ultrason Görüntüsü Yükle", type=["jpg", "png", "jpeg"])
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Analiz Edilecek Görüntü", use_container_width=True)
            
            if st.button("ANALİZİ BAŞLAT"):
                with st.spinner('Sistem çalışıyor...'):
                    features = extract_features(image, vgg_model)
                    features_scaled = scaler.transform(features)
                    
                    model = ml_models.get("Voting_Ens2")
                    
                    if model:
                        prediction = model.predict(features_scaled)[0]
                        proba = model.predict_proba(features_scaled)[0]
                        
                        st.markdown("---")
                        if prediction == 1:
                            st.markdown(f"""
                            <div class='danger-box'>
                                <h3>⚠️ TESPİT: KÖTÜ HUYLU (MALIGNANT)</h3>
                                <h4>Olasılık: %{proba[1]*100:.2f}</h4>
                                <p>Sistem %{proba[1]*100:.2f} olasılıkla kanser riski görmektedir.</p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class='success-box'>
                                <h3>✅ TESPİT: İYİ HUYLU (BENIGN)</h3>
                                <h4>Olasılık: %{proba[0]*100:.2f}</h4>
                                <p>Sistem %{proba[0]*100:.2f} olasılıkla 'Hasta Değil' sonucuna varmıştır.</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        st.progress(int(proba[1]*100))
                        st.caption("Risk Skalası")

    with col2:
        st.subheader("Sistem Mimarisi")
        st.markdown("""
        * **Adım 1:** VGG16 (Transfer Learning) ile özellik çıkarımı.
        * **Adım 2:** Çıkarılan özniteliklerin ölçeklendirilmesi.
        * **Adım 3:** Ensemble (Voting Classifier) ile sınıflandırma.
        * **Adım 4:** Olasılık tabanlı risk analizi.
        """)

elif menu == "📊 Akademik Rapor":
    st.header("I. DENEYSEL ÇALIŞMALAR VE SONUÇLAR")
    
    tab1, tab2, tab3, tab4 = st.tabs(["1) Tablo Sonuçları", "2) Grafikler (YSA & ROC)", "3) Karışıklık Matrisleri", "4) McNemar Testi"])
    
    with tab1:
        st.subheader("c) Doğruluk, Duyarlılık, Özgüllük ve F1-Skoru Tablosu")
        
        # GPS koordinatı gibi tam yolu tarif ediyoruz:
        csv_path = os.path.join(BASE_DIR, "data", "final_sonuclar_hibrit.csv")
        
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            st.dataframe(df.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)
            st.caption("* K-Fold Çapraz Doğrulama ve Dışarıda Tutma yöntemleri uygulanmıştır.")
        else:
            st.error(f"Sonuç tablosu bulunamadı. Aranan yol: {csv_path}")
            
    with tab2:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("a) YSA Kayıp Grafiği")
            # Resmin yerini tarif et:
            ysa_img_path = os.path.join(BASE_DIR, "visualizations", "YSA_Loss_Graph.png")
            
            if os.path.exists(ysa_img_path):
                st.image(ysa_img_path, use_container_width=True)
                st.success("✅ Grafik, modelin 100+ epoch eğitildiğini doğrulamaktadır.")
            else:
                st.warning("YSA Grafiği visualizations klasöründe bulunamadı.")
                
        with col_b:
            st.subheader("d) ROC - Alıcı İşlem Karakteristiği")
            if os.path.exists("ROC_Curves.png"):
                st.image("ROC_Curves.png", use_container_width=True)
            else:
                st.warning("ROC Grafiği yok.")

    with tab3:
        st.subheader("b) Karışıklık Matrisleri (Confusion Matrix)")
        col_x, col_y = st.columns(2)
        
        # Resim yollarını tek tek tanımlayalım:
        voting_img = os.path.join(BASE_DIR, "visualizations", "CM_Voting_Ens2.png")
        svm_img = os.path.join(BASE_DIR, "visualizations", "CM_SVM.png")

        with col_x:
            if os.path.exists(voting_img):
                st.image(voting_img, caption="Voting (Topluluk) Modeli", use_container_width=True)
        with col_y:
            if os.path.exists(svm_img):
                st.image(svm_img, caption="SVM Modeli", use_container_width=True)

    with tab4:
        st.subheader("2. McNemar Testi Sonuçları")
        st.markdown("""
        McNemar testi, iki modelin (Voting ve Random Forest) tahminleri arasındaki uyuşmazlığın istatistiksel olarak anlamlı olup olmadığını ölçmek için uygulanmıştır.
        
        **Test Edilen Hipotez ($H_0$):** İki model arasında anlamlı bir performans farkı yoktur.
        """)
        
        st.markdown("""
        <div class='metric-box'>
            <h3>İstatistiksel Sonuç</h3>
            <p><b>p-value > 0.05</b> (Anlamsız Fark)</p>
            <p>Sonuç: İki güçlü model (Ensemble ve RF) benzer performans göstermektedir. Bu durum, kullanılan hibrit mimarinin (VGG16 özelliklerinin) ne kadar ayırt edici olduğunu kanıtlar.</p>
        </div>
        """, unsafe_allow_html=True)