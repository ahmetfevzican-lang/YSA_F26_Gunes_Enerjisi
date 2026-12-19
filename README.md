# Güneş Enerjisi Üretiminin Makine Öğrenmesi ve Yapay Sinir Ağı Modelleriyle Sınıflandırılması

**Ders:** Yapay Sinir Ağları (F26) – Dönem Ödevi
**Öğrenci:** Ahmet Fevzi CAN – 202612696010

## Özet
2017–2022 yıllarına ait 15 dakikalık güneş paneli üretim ve hava durumu verisiyle, gündüz saatlerindeki bir aralığın "yüksek üretim" olup olmayacağı ikili sınıflandırma problemi olarak ele alınmıştır. Beş farklı algoritma ailesi (Logistic Regression, Decision Tree, Random Forest, SVM (RBF), Yapay Sinir Ağı / MLP) aynı kronolojik bölme (eğitim 2017–2020, doğrulama 2021, test 2022) ve aynı scikit-learn `Pipeline` ön işleme hattıyla eğitilmiştir. Ölçekleme, kodlama ve hedef eşiği yalnızca eğitim verisinden öğrenilmiştir (veri sızıntısı yok). ANN için dört farklı mimari/hiperparametre kombinasyonu erken durdurmayla denenmiştir.

| Model (test, 2022) | F1 | ROC-AUC |
|---|---|---|
| Random Forest | 0,939 | 0,975 |
| ANN (128-64-32, ReLU) | 0,933 | – |
| Logistic Regression (baseline) | 0,913 | – |

Ayrıntılı sonuçlar notebook çıktılarında ve raporlardadır.

## Dosyalar
| Dosya | İçerik |
|---|---|
| `Gunes_Enerjisi_Model_Gelistirme.ipynb` | Ana kod; tüm çıktılar (tablolar, grafikler) kayıtlı |
| `Gunes_Enerjisi_Model_Gelistirme.py` | Notebook'un düz Python sürümü |
| `sekiller/` | Kodun ürettiği şekiller (600 dpi PNG) |
| `veriseti/` | Veri setinin konacağı klasör (indirme bağlantısı içeride) |

## Veri seti
Renewable Power Generation and Weather Conditions (Kaggle):
https://www.kaggle.com/datasets/pythonafroz/renewable-power-generation-and-weather-conditions

`Renewable.csv` dosyasını indirip `veriseti/` klasörüne koyun.

## Çalıştırma
```bash
pip install -r requirements.txt
jupyter notebook Gunes_Enerjisi_Model_Gelistirme.ipynb
# veya
python Gunes_Enerjisi_Model_Gelistirme.py
```
Sonuçlar `RANDOM_STATE = 42` ile tekrar üretilebilir.

## Yapay zekâ kullanımı
Kodun yazılması/düzenlenmesi ve rapor taslaklarının hazırlanmasında yapay zekâ aracı (Claude, Anthropic) kullanılmıştır. Kod çalıştırılmış ve sonuçlar kontrol edilmiştir.
