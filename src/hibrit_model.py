import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

# Derin Öğrenme (Özellik Çıkarımı için)
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

# Sklearn Kütüphaneleri
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score, roc_curve, auc

# Modeller
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier

# İstatistik Testi
from statsmodels.stats.contingency_tables import mcnemar

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# AYARLAR
# ---------------------------------------------------------
DATA_PATH = "Dataset_BUSI_with_GT"  # Klasör adın
IMG_SIZE = 224  # VGG16 için standart boyut
MODEL_SAVE_DIR = "models_hibrit"

if not os.path.exists(MODEL_SAVE_DIR):
    os.makedirs(MODEL_SAVE_DIR)

# ---------------------------------------------------------
# 1. VERİ YÜKLEME VE İŞLEME
# ---------------------------------------------------------
print("⏳ 1. Resimler yükleniyor ve Derin Öğrenme ile özellik çıkarılıyor...")
print("   (Bu işlem bilgisayar hızına göre 1-2 dakika sürebilir, lütfen bekleyin)\n")

# VGG16 Modelini Yükle (Son katmanı atıyoruz, sadece özellik çıkarıcı olarak kullanacağız)
vgg_model = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
# Modeli eğitmeyeceğiz, sadece kullanacağız
for layer in vgg_model.layers:
    layer.trainable = False

def extract_features(img_path):
    """Resmi okur ve VGG16'dan geçirip sayısal vektöre çevirir."""
    try:
        img = cv2.imread(img_path)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = np.expand_dims(img, axis=0)
        img = preprocess_input(img)
        
        # Özellik Çıkarımı
        features = vgg_model.predict(img, verbose=0)
        return features.flatten() # Tek boyutlu hale getir
    except Exception as e:
        return None

X_features = []
y_labels = []

# Sınıfları Tanımla
# Benign (İyi) ve Normal -> 0 (Kanser Değil)
# Malignant (Kötü) -> 1 (Kanser)
classes = {'benign': 0, 'normal': 0, 'malignant': 1}

total_images = 0
for category, label in classes.items():
    folder_path = os.path.join(DATA_PATH, category)
    if not os.path.exists(folder_path):
        print(f"UYARI: {folder_path} bulunamadı! Klasör ismini kontrol et.")
        continue
        
    for img_name in os.listdir(folder_path):
        if img_name.endswith(('.png', '.jpg', '.jpeg')) and "_mask" not in img_name: # Maske dosyalarını atla
            img_path = os.path.join(folder_path, img_name)
            feat = extract_features(img_path)
            if feat is not None:
                X_features.append(feat)
                y_labels.append(label)
                total_images += 1
                if total_images % 50 == 0:
                    print(f"   -> {total_images} resim işlendi...", end='\r')

print(f"\n✅ Toplam {len(X_features)} resim işlendi ve özellik vektörüne dönüştürüldü.")

X = np.array(X_features)
y = np.array(y_labels)

# Eğitim/Test Ayrımı (%70 Eğitim, %30 Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Ölçeklendirme
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Scaler'ı kaydet 
joblib.dump(scaler, f"{MODEL_SAVE_DIR}/scaler.pkl")

# ---------------------------------------------------------
# 2. MODELLERİ TANIMLA VE EĞİT
# ---------------------------------------------------------
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(probability=True, kernel='linear', random_state=42),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "YSA (MLP)": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=200, random_state=42),
    "Random Forest (Ens.1)": RandomForestClassifier(n_estimators=100, random_state=42)
}

# Voting Classifier (Ensemble 2)
clf1 = LogisticRegression(max_iter=1000, random_state=42)
clf2 = RandomForestClassifier(n_estimators=100, random_state=42)
clf3 = SVC(probability=True, kernel='linear', random_state=42)
voting_model = VotingClassifier(estimators=[('lr', clf1), ('rf', clf2), ('svm', clf3)], voting='soft')
classifiers["Voting (Ens.2)"] = voting_model

results_df = pd.DataFrame(columns=["Model", "Accuracy", "Recall", "Specificity", "Precision", "F1-Score", "K-Fold Mean"])
predictions = {}

print("\n🚀 Modeller eğitiliyor (Bu kısım biraz sürebilir)...\n")
plt.figure(figsize=(10, 8)) # ROC Kanvası

for name, model in classifiers.items():
    # Eğit
    model.fit(X_train_scaled, y_train)
    
    # Test Et
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
    predictions[name] = y_pred
    
    # Metrikler
    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    spec = tn / (tn + fp)
    
    # K-Fold Cross Validation (5 katlı yapıyoruz çünkü veri boyutu büyük)
    kfold_score = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy').mean()
    
    print(f"✅ {name:25} -> Acc: %{acc*100:.2f} | K-Fold: %{kfold_score*100:.2f}")
    
    # Sonuçları Kaydet
    new_row = pd.DataFrame({
        "Model": [name], "Accuracy": [acc], "Recall": [rec], 
        "Specificity": [spec], "Precision": [prec], "F1-Score": [f1], "K-Fold Mean": [kfold_score]
    })
    results_df = pd.concat([results_df, new_row], ignore_index=True)
    joblib.dump(model, f"{MODEL_SAVE_DIR}/{name.replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')}.pkl")
    
    # Confusion Matrix Çiz
    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
    plt.title(f"{name} - Confusion Matrix")
    plt.ylabel("Gerçek")
    plt.xlabel("Tahmin")
    plt.tight_layout()
    plt.savefig(f"CM_{name.replace(' ', '_')}.png")
    plt.close()
    
    # ROC Eğrisi
    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.figure(1)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')

# ROC Kaydet
plt.figure(1)
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves - Hibrit Model')
plt.legend(loc="lower right")
plt.savefig("ROC_Curves.png")
plt.close()

# ---------------------------------------------------------
# 3. YSA KAYIP GRAFİĞİ VE MCNEMAR
# ---------------------------------------------------------
print("\n📈 YSA Kayıp Grafiği oluşturuluyor...")
ysa_model = classifiers["YSA (MLP)"]
plt.figure(figsize=(8, 5))
plt.plot(ysa_model.loss_curve_)
plt.title("YSA Eğitim Kayıp Grafiği (Loss Curve)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.savefig("YSA_Loss_Graph.png")
plt.close()

print("\n🔍 McNemar Testi (Voting vs Random Forest)...")
y_pred_A = predictions["Voting (Ens.2)"]
y_pred_B = predictions["Random Forest (Ens.1)"]

both_correct = np.sum((y_pred_A == y_test) & (y_pred_B == y_test))
only_A = np.sum((y_pred_A == y_test) & (y_pred_B != y_test))
only_B = np.sum((y_pred_A != y_test) & (y_pred_B == y_test))
both_wrong = np.sum((y_pred_A != y_test) & (y_pred_B != y_test))

contingency_table = [[both_correct, only_A], [only_B, both_wrong]]
result = mcnemar(contingency_table, exact=True)
print(f"   McNemar p-value: {result.pvalue:.4f}")

# Sonuç Tablosunu Kaydet
results_df.to_csv("final_sonuclar_hibrit.csv", index=False)

print("\n🎉 TEBRİKLER! HİBRİT MİMARİ BAŞARIYLA TAMAMLANDI.")