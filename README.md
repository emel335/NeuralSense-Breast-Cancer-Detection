NeuralSense: Hibrit Derin Öğrenme ile Meme Kanseri Teşhis Sistemi
NeuralSense, medikal görüntü analizinde teşhis doğruluğunu artırmak amacıyla geliştirilmiş, VGG16 tabanlı transfer öğrenme ve Topluluk Öğrenmesi (Ensemble Learning) yöntemlerini birleştiren hibrit bir karar destek sistemidir.


📌 Proje Özeti
Bu çalışma, ultrason görüntüleri üzerinden meme kanserini (İyi Huylu / Kötü Huylu) otomatik ve yüksek doğrulukla sınıflandırmayı hedefler. Geleneksel yöntemlerin öznelliğini azaltmak ve radyologlara yardımcı bir araç sunmak amacıyla tasarlanmıştır.




🚀 Teknik Mimari
Sistem "Hibrit Mimari" yaklaşımıyla geliştirilmiştir:



Öznitelik Çıkarımı (Feature Extraction): ImageNet üzerinde önceden eğitilmiş VGG16 konvolüsyonel sinir ağı modeli kullanılmıştır.


Sınıflandırma: Elde edilen derin öznitelikler; Lojistik Regresyon, KNN, SVM, Naive Bayes ve Karar Ağaçları algoritmaları ile işlenmiştir.




Topluluk Öğrenmesi: Nihai karar, bu modellerin kolektif zekasından faydalanan Voting Classifier (Yumuşak Oylama) mekanizması ile verilmektedir.


📊 Başarı Metrikleri
Deneysel sonuçlar, hibrit modelin oldukça kararlı ve güvenilir olduğunu göstermektedir:



Doğruluk (Accuracy): %83.3 test başarısı ve %85.9 çapraz doğrulama (K-Fold) başarısı.


Ayırt Etme Yeteneği: 0.89 AUC değeri ile kanserli ve kansersiz dokuyu yüksek hassasiyetle ayırma.



Kararlılık: Yapay Sinir Ağı (MLP) bileşeni yaklaşık 20. epoch'tan sonra stabilize olmuştur.

🛠 Kullanılan Teknolojiler

Dil: Python 


Kütüphaneler: TensorFlow, Keras, Scikit-learn, OpenCV, Pandas, NumPy 


Arayüz: Streamlit 


📂 Klasör Yapısı

src/: Arayüz ve modelin temel fonksiyon kodları (kanser_arayuz.py, hibrit_model.py).


models_hibrit/: Önceden eğitilmiş .pkl formatındaki sınıflandırıcılar ve ölçekleyici (scaler).


visualizations/: Karışıklık matrisleri (Confusion Matrices), ROC eğrileri ve eğitim kayıp grafikleri.


Dataset_BUSI_with_GT/: Eğitimde kullanılan ultrason görüntüsü veri seti.