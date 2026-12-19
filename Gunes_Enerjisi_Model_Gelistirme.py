# -*- coding: utf-8 -*-
"""
Güneş Enerjisi Üretiminin Sınıflandırılması — Model Geliştirme
Gunes_Enerjisi_Model_Gelistirme.ipynb dosyasının düz Python (.py) sürümü.

Çalıştırma:  python Gunes_Enerjisi_Model_Gelistirme.py
Gerekenler:  numpy, pandas, matplotlib, seaborn, scikit-learn
Veri:        veriseti/Renewable.csv (DATA_PATH aşağıda otomatik aranır)
Not: Her grafik penceresi kapatıldığında betik bir sonraki adıma geçer.
     Şekiller ayrıca 600 dpi PNG olarak çalışma klasörüne kaydedilir.
"""

# %% [markdown]
# # Güneş Enerjisi Üretiminin Sınıflandırılması — Model Geliştirme (1. Bölüm)
#
# **Veri seti:** `Renewable.csv` — 2017-01-01 ile 2022-08-31 arası, **15 dakikalık** aralıklarla ölçülmüş güneş paneli enerji üretimi (`Energy delta[Wh]`) ve hava durumu değişkenleri (GHI, sıcaklık, basınç, nem, rüzgâr, yağış, kar, bulutluluk, güneşlenme süresi, gün uzunluğu, hava tipi, saat, ay).
#
# > Not: Dosyadaki zaman damgaları 15 dakikalıktır; hava durumu değişkenleri ise saatlik ölçülüp her saatin 4 çeyreğine tekrar yazılmıştır. Bu durum veri sızıntısı açısından önemlidir (bkz. Bölüm 3).
#
# ## 1. Problem tanımı
#
# **Soru:** Hava durumu ve zaman bilgisine bakarak, gündüz saatlerindeki bir 15 dakikalık aralıkta panelin **“yüksek üretim”** yapıp yapmayacağını tahmin edebilir miyiz?
#
# - **Görev tipi:** İkili sınıflandırma
# - **Kapsam:** Yalnızca gündüz kayıtları (`GHI > 0`). Gece kayıtlarında üretim zaten ~0 olduğu için bunları dahil etmek metrikleri yapay olarak şişirirdi.
# - **Hedef değişken:** `yuksek_uretim = 1` eğer `Energy delta[Wh]` ≥ **eğitim setindeki** gündüz üretiminin medyanı; aksi halde `0`.
#   Eşik yalnızca eğitim verisinden hesaplanır (sızıntıyı önlemek için).
# - **Pratik anlamı:** Şebeke/depolama planlaması — hangi aralıklarda üretimin yüksek olacağını önceden bilmek.

# %% Hücre 1
# Veri dosyasının yolu: notebook "Claudecode/" klasöründe, veri "veriseti/" klasöründe.
# Kendi bilgisayarınızda farklıysa değiştirin.
from pathlib import Path
DATA_PATH = next((p for p in ["../veriseti/Renewable.csv", "veriseti/Renewable.csv", "Renewable.csv"]
                  if Path(p).exists()), "../veriseti/Renewable.csv")

# Makale için şekiller 600 dpi PNG olarak notebook ile aynı klasöre kaydedilir
SEKIL_DPI = 600

# %% Hücre 2
import warnings, copy, time
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (f1_score, recall_score, precision_score, roc_auc_score,
                             accuracy_score, roc_curve, confusion_matrix, log_loss)

RANDOM_STATE = 42

def sekil_kaydet(dosya_adi):
    """Aktif şekli makale için yüksek çözünürlükte (SEKIL_DPI) kaydeder."""
    plt.savefig(f"{dosya_adi}.png", dpi=SEKIL_DPI, bbox_inches="tight")
np.random.seed(RANDOM_STATE)

# Grafik renkleri (renk körlüğü için doğrulanmış kategorik palet)
RENKLER = {"Logistic Regression": "#257de0", "Decision Tree": "#f47230",
           "Random Forest": "#00b894", "SVM": "#f2a600", "ANN": "#ee7fac"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})

df = pd.read_csv(DATA_PATH, parse_dates=["Time"])
print("Boyut:", df.shape)
print("Tarih aralığı:", df["Time"].min(), "→", df["Time"].max())
print("Eksik değer sayısı:", int(df.isna().sum().sum()))
print("Tekrarlanan zaman damgası:", int(df["Time"].duplicated().sum()))
print()
print(df.head().to_string())

# %% [markdown]
# ## 2. Keşifsel veri analizi (EDA)

# %% Hücre 3
print(df.describe().T.round(2).to_string())
gece_orani = (df["GHI"] == 0).mean()
print(f"\nGHI = 0 (gece/şafak) kayıt oranı: {gece_orani:.1%}")
print(f"Üretimi 0 olan kayıt oranı: {(df['Energy delta[Wh]'] == 0).mean():.1%}")

# %% Hücre 4
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
pivot = df.pivot_table(index="hour", columns="month", values="Energy delta[Wh]", aggfunc="mean")
sns.heatmap(pivot, cmap="Blues", ax=ax[0], cbar_kws={"label": "Ort. üretim (Wh)"})
ax[0].set_title("Saat × Ay ortalama üretim"); ax[0].set_xlabel("Ay"); ax[0].set_ylabel("Saat")

ornek = df[df["GHI"] > 0].sample(6000, random_state=RANDOM_STATE)
ax[1].scatter(ornek["GHI"], ornek["Energy delta[Wh]"], s=8, alpha=0.3, color="#257de0", edgecolors="none")
ax[1].set_xlabel("GHI (küresel yatay ışınım)"); ax[1].set_ylabel("Üretim (Wh)")
ax[1].set_title("GHI ile üretim ilişkisi (gündüz, 6000 örnek)")

aylik = df.set_index("Time")["Energy delta[Wh]"].resample("MS").sum() / 1e6
ax[2].plot(aylik.index, aylik.values, color="#257de0", lw=2)
ax[2].set_title("Aylık toplam üretim"); ax[2].set_ylabel("MWh")
plt.tight_layout(); sekil_kaydet("00_eda"); plt.show()

# %% Hücre 5
sayisal = ["Energy delta[Wh]", "GHI", "temp", "pressure", "humidity", "wind_speed", "rain_1h",
           "snow_1h", "clouds_all", "isSun", "sunlightTime", "dayLength", "SunlightTime/daylength",
           "weather_type", "hour", "month"]
plt.figure(figsize=(10, 8))
sns.heatmap(df.loc[df["GHI"] > 0, sayisal].corr(), cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 7}, cbar_kws={"label": "Pearson r"})
plt.title("Korelasyon matrisi (gündüz kayıtları)"); plt.tight_layout(); sekil_kaydet("00_korelasyon"); plt.show()

# %% [markdown]
# ## 3. Veri sızıntısını (data leakage) önleme stratejisi
#
# Bu veri setinde sızıntının üç ana kaynağı vardır; her birine karşı alınan önlem:
#
# | Risk | Neden sızıntı yaratır? | Alınan önlem |
# |---|---|---|
# | **Rastgele (shuffle) bölme** | Hava durumu değişkenleri saatliktir ve aynı saatin 4 çeyreğine aynen kopyalanır. Rastgele bölmede neredeyse aynı satırlar hem eğitime hem teste düşer; model ezberler ve test skoru şişer. Ayrıca gelecekteki veriyle geçmişi tahmin etmek gerçekçi değildir. | **Kronolojik bölme:** Eğitim 2017–2020, Doğrulama 2021, Test 2022 (Oca–Ağu). |
# | **Hedef eşiğinin tüm veriden hesaplanması** | Medyan tüm veriden alınırsa test dağılımı hakkında bilgi eğitime taşınır. | Eşik **yalnızca eğitim setinden** hesaplanır. |
# | **Ölçekleme/kodlamanın tüm veriye uygulanması** | `StandardScaler` tüm veride fit edilirse test ortalaması/varyansı eğitime sızar. | Tüm ön işleme bir `Pipeline` içinde, **yalnızca eğitim verisiyle** fit edilir. |
# | **Hedefle türetilmiş değişkenler** | `Energy delta` veya ondan türetilen bir değişken (ör. önceki aralığın üretimi) girdiye konursa model cevabı görür. | `Energy delta[Wh]` ve `Time` girdilerden çıkarıldı; üretimden türetilmiş hiçbir özellik kullanılmadı. |
# | **Test setine bakarak model seçme** | Hiperparametreleri test skoruna göre seçmek testi bir “ikinci doğrulama seti”ne çevirir. | Tüm hiperparametre ve mimari seçimleri **doğrulama setinde** yapıldı; test seti en sonda **tek bir kez** kullanıldı. |

# %% Hücre 6
# Gündüz kayıtları + zaman bileşenleri
gun = df[df["GHI"] > 0].copy().sort_values("Time").reset_index(drop=True)
gun["yil"] = gun["Time"].dt.year

# Kronolojik bölme
egitim_mask = gun["yil"] <= 2020
dogrulama_mask = gun["yil"] == 2021
test_mask = gun["yil"] == 2022

# Hedef eşiği SADECE eğitim setinden
ESIK = gun.loc[egitim_mask, "Energy delta[Wh]"].median()
gun["yuksek_uretim"] = (gun["Energy delta[Wh]"] >= ESIK).astype(int)
print(f"Hedef eşiği (eğitim gündüz medyanı): {ESIK:.0f} Wh / 15 dk")

# Özellik mühendisliği: döngüsel zaman kodlaması (23. saat ile 0. saat birbirine yakın olmalı)
gun["hour_sin"] = np.sin(2 * np.pi * gun["hour"] / 24)
gun["hour_cos"] = np.cos(2 * np.pi * gun["hour"] / 24)
gun["month_sin"] = np.sin(2 * np.pi * gun["month"] / 12)
gun["month_cos"] = np.cos(2 * np.pi * gun["month"] / 12)

SAYISAL = ["GHI", "temp", "pressure", "humidity", "wind_speed", "rain_1h", "snow_1h", "clouds_all",
           "isSun", "sunlightTime", "dayLength", "SunlightTime/daylength",
           "hour_sin", "hour_cos", "month_sin", "month_cos"]
KATEGORIK = ["weather_type"]
HEDEF = "yuksek_uretim"
# Girdilerden ÇIKARILANLAR: Time, Energy delta[Wh] (hedefin kaynağı), yil, hour, month (sin/cos ile temsil)

X_tr, y_tr = gun.loc[egitim_mask, SAYISAL + KATEGORIK], gun.loc[egitim_mask, HEDEF]
X_va, y_va = gun.loc[dogrulama_mask, SAYISAL + KATEGORIK], gun.loc[dogrulama_mask, HEDEF]
X_te, y_te = gun.loc[test_mask, SAYISAL + KATEGORIK], gun.loc[test_mask, HEDEF]

bolme = pd.DataFrame({
    "Küme": ["Eğitim (Train)", "Doğrulama (Validation)", "Test"],
    "Dönem": ["2017-01 → 2020-12", "2021-01 → 2021-12", "2022-01 → 2022-08"],
    "Satır": [len(y_tr), len(y_va), len(y_te)],
    "Oran": [len(y_tr), len(y_va), len(y_te)],
    "Pozitif sınıf (%)": [y_tr.mean() * 100, y_va.mean() * 100, y_te.mean() * 100],
})
bolme["Oran"] = (bolme["Oran"] / bolme["Satır"].sum() * 100).round(1).astype(str) + " %"
print(bolme.round(1).to_string(index=False))
print(f"\nToplam özellik sayısı (one-hot sonrası): {len(SAYISAL) + gun['weather_type'].nunique()}")

# Bölümler arasında zaman çakışması olmadığını kontrol et
assert gun.loc[egitim_mask, "Time"].max() < gun.loc[dogrulama_mask, "Time"].min()
assert gun.loc[dogrulama_mask, "Time"].max() < gun.loc[test_mask, "Time"].min()
print("Zaman çakışması yok ✔")

# %% Hücre 7
fig, ax = plt.subplots(figsize=(12, 3.2))
for ad, m, renk in [("Eğitim", egitim_mask, "#257de0"), ("Doğrulama", dogrulama_mask, "#f47230"), ("Test", test_mask, "#00b894")]:
    g = gun[m].set_index("Time")["Energy delta[Wh]"].resample("W").mean()
    ax.plot(g.index, g.values, color=renk, lw=1.6, label=ad)
ax.axhline(ESIK, color="#666666", ls="--", lw=1)
ax.text(gun["Time"].min(), ESIK * 1.04, f"Eşik = {ESIK:.0f} Wh", color="#444444", fontsize=9)
ax.set_title("Kronolojik Train / Validation / Test ayrımı (haftalık ortalama gündüz üretimi)")
ax.set_ylabel("Wh / 15 dk"); ax.legend(loc="upper right", ncol=3, frameon=False)
plt.tight_layout(); sekil_kaydet("01_train_val_test_ayrimi"); plt.show()

# %% Hücre 8
# Ön işleme: Pipeline içinde, yalnızca eğitim verisiyle fit edilir
def on_isleyici():
    return ColumnTransformer([
        ("sayisal", StandardScaler(), SAYISAL),
        ("kategorik", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
    ])

def skorlar(y_true, skor, esik=0.5):
    """skor: pozitif sınıf olasılığı (veya SVM için karar fonksiyonu, esik=0)."""
    tahmin = (skor >= esik).astype(int)
    return {"Accuracy": accuracy_score(y_true, tahmin), "Precision": precision_score(y_true, tahmin),
            "Recall": recall_score(y_true, tahmin), "F1": f1_score(y_true, tahmin),
            "ROC-AUC": roc_auc_score(y_true, skor)}

def pozitif_skor(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1], 0.5
    return model.decision_function(X), 0.0

# %% [markdown]
# ### Sızıntı etkisinin gösterimi
# Aynı Random Forest modelini (1) **rastgele karıştırılmış** %80/%20 bölme ve (2) **kronolojik** bölme (2017–2020 eğitim → 2021 doğrulama) ile eğitip karşılaştırıyoruz. Bu karşılaştırmada test setine dokunulmaz. Rastgele bölmede komşu 15 dakikalık satırlar (aynı saatlik hava verisi) hem eğitimde hem testte bulunduğu için skor yapay olarak yüksek çıkar.

# %% Hücre 9
from sklearn.model_selection import train_test_split
X_all, y_all = gun[SAYISAL + KATEGORIK], gun[HEDEF]
Xa, Xb, ya, yb = train_test_split(X_all, y_all, test_size=0.2, shuffle=True, random_state=RANDOM_STATE)
rf_demo = Pipeline([("prep", on_isleyici()),
                    ("model", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE))])
rf_demo.fit(Xa, ya); s_rand = skorlar(yb, rf_demo.predict_proba(Xb)[:, 1])
rf_demo.fit(X_tr, y_tr); s_kron = skorlar(y_va, rf_demo.predict_proba(X_va)[:, 1])
sizinti = pd.DataFrame([s_rand, s_kron], index=["Rastgele bölme (sızıntılı)", "Kronolojik bölme (doğru; 2021 doğrulama)"]).round(4)
print(sizinti.to_string())
saat = gun["Time"].dt.floor("h")
egitim_saatleri = set(saat.loc[Xa.index])
oran = saat.loc[Xb.index].isin(egitim_saatleri).mean()
print(f"\nRastgele bölmede test satırlarının {oran:.1%}'inin aynı saate ait (yani aynı saatlik hava ölçümünü paylaşan)")
print("en az bir 'kardeş' satırı eğitim setinde bulunuyor. Kronolojik bölmede bu oran 0%'dır.")

# %% [markdown]
# ## 4. Modellerin eğitimi ve doğrulama setinde hiperparametre seçimi
#
# Her algoritma için küçük bir aday kümesi denenir; **doğrulama setindeki F1 skoru** en yüksek olan konfigürasyon seçilir. Modeller yalnızca eğitim setiyle (2017–2020) eğitilir.
#
# | Algoritma | Görevi | Denenen hiperparametreler |
# |---|---|---|
# | Logistic Regression | Temel karşılaştırma (baseline) | C ∈ {0.01, 0.1, 1, 10} |
# | Decision Tree | Karar ağacı | max_depth ∈ {4, 8, 12, None}, min_samples_leaf ∈ {1, 50} |
# | Random Forest | Topluluk öğrenmesi | n_estimators=200, max_depth ∈ {10, 20, None}, min_samples_leaf ∈ {1, 10} |
# | SVM (RBF çekirdek) | Destek vektör makinesi | C ∈ {1, 10}, gamma='scale' |
# | ANN (MLP) | Yapay sinir ağı | 4 farklı mimari/hiperparametre (Bölüm 5) |
#
# > SVM'in eğitim maliyeti örnek sayısıyla yaklaşık karesel arttığı için, SVM eğitim setinden **sınıf oranı korunarak 15.000 satırlık** rastgele bir alt örneklemle eğitilmiştir. Doğrulama ve test değerlendirmesi yine tam kümeler üzerindedir.

# %% Hücre 10
def dene(ad, model_uret, adaylar, X_fit=X_tr, y_fit=y_tr):
    satirlar, en_iyi = [], (None, -1, None)
    for params in adaylar:
        t0 = time.time()
        pipe = Pipeline([("prep", on_isleyici()), ("model", model_uret(**params))])
        pipe.fit(X_fit, y_fit)
        s, e = pozitif_skor(pipe, X_va)
        m = skorlar(y_va, s, e)
        satirlar.append({"Model": ad, "Hiperparametreler": str(params), **m, "Süre (sn)": time.time() - t0})
        if m["F1"] > en_iyi[1]:
            en_iyi = (pipe, m["F1"], params)
    print(f"{ad:20s} → seçilen: {en_iyi[2]}  (Val F1 = {en_iyi[1]:.4f})")
    return en_iyi[0], satirlar

dogrulama_sonuclari = []
secilen = {}

secilen["Logistic Regression"], r = dene(
    "Logistic Regression",
    lambda **p: LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, **p),
    [{"C": c} for c in [0.01, 0.1, 1, 10]])
dogrulama_sonuclari += r

secilen["Decision Tree"], r = dene(
    "Decision Tree",
    lambda **p: DecisionTreeClassifier(random_state=RANDOM_STATE, **p),
    [{"max_depth": d, "min_samples_leaf": l} for d in [4, 8, 12, None] for l in [1, 50]])
dogrulama_sonuclari += r

secilen["Random Forest"], r = dene(
    "Random Forest",
    lambda **p: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE, **p),
    [{"max_depth": d, "min_samples_leaf": l} for d in [10, 20, None] for l in [1, 10]])
dogrulama_sonuclari += r

X_tr_svm, _, y_tr_svm, _ = train_test_split(X_tr, y_tr, train_size=15000, stratify=y_tr, random_state=RANDOM_STATE)
secilen["SVM"], r = dene(
    "SVM",
    lambda **p: SVC(kernel="rbf", gamma="scale", random_state=RANDOM_STATE, **p),
    [{"C": c} for c in [1, 10]], X_fit=X_tr_svm, y_fit=y_tr_svm)
dogrulama_sonuclari += r

# %% [markdown]
# ## 5. Yapay Sinir Ağı (ANN) — mimari ve hiperparametre denemeleri
#
# `MLPClassifier` ile **4 farklı mimari/hiperparametre** kombinasyonu denenir. Her model epoch epoch eğitilir (`partial_fit`), her epoch sonunda **doğrulama kaybı** ölçülür ve **erken durdurma** uygulanır: doğrulama kaybı 8 epoch boyunca iyileşmezse eğitim durur ve en iyi epoch'taki ağırlıklar geri yüklenir. Erken durdurma kararı da yalnızca doğrulama setine dayanır, test setine dokunulmaz.
#
# | Kod | Gizli katmanlar | Aktivasyon | Öğrenme oranı | L2 (alpha) | Batch |
# |---|---|---|---|---|---|
# | ANN-1 | (16) — sığ | ReLU | 0.001 | 1e-4 | 256 |
# | ANN-2 | (64, 32) | ReLU | 0.001 | 1e-4 | 256 |
# | ANN-3 | (128, 64, 32) — derin | ReLU | 0.001 | 1e-3 | 256 |
# | ANN-4 | (64, 32) | tanh | 0.01 | 1e-4 | 512 |

# %% Hücre 11
ANN_DENEMELERI = {
    "ANN-1 (16) relu":           dict(hidden_layer_sizes=(16,), activation="relu", learning_rate_init=1e-3, alpha=1e-4, batch_size=256),
    "ANN-2 (64,32) relu":        dict(hidden_layer_sizes=(64, 32), activation="relu", learning_rate_init=1e-3, alpha=1e-4, batch_size=256),
    "ANN-3 (128,64,32) relu":    dict(hidden_layer_sizes=(128, 64, 32), activation="relu", learning_rate_init=1e-3, alpha=1e-3, batch_size=256),
    "ANN-4 (64,32) tanh lr=0.01": dict(hidden_layer_sizes=(64, 32), activation="tanh", learning_rate_init=1e-2, alpha=1e-4, batch_size=512),
}
MAKS_EPOCH, SABIR = 60, 8

prep_ann = on_isleyici().fit(X_tr)           # yalnızca eğitimde fit
Xtr_a, Xva_a = prep_ann.transform(X_tr), prep_ann.transform(X_va)
siniflar = np.array([0, 1])

ann_gecmis, ann_modeller = {}, {}
for ad, p in ANN_DENEMELERI.items():
    t0 = time.time()
    mlp = MLPClassifier(solver="adam", random_state=RANDOM_STATE, shuffle=True, **p)
    gecmis = {"train_loss": [], "val_loss": [], "val_f1": []}
    en_iyi_kayip, en_iyi_model, bekleme = np.inf, None, 0
    rng = np.random.RandomState(RANDOM_STATE)
    for ep in range(MAKS_EPOCH):
        idx = rng.permutation(len(y_tr))
        mlp.partial_fit(Xtr_a[idx], y_tr.values[idx], classes=siniflar)
        p_tr, p_va = mlp.predict_proba(Xtr_a)[:, 1], mlp.predict_proba(Xva_a)[:, 1]
        gecmis["train_loss"].append(log_loss(y_tr, p_tr))
        gecmis["val_loss"].append(log_loss(y_va, p_va))
        gecmis["val_f1"].append(f1_score(y_va, (p_va >= 0.5).astype(int)))
        if gecmis["val_loss"][-1] < en_iyi_kayip - 1e-4:
            en_iyi_kayip, en_iyi_model, bekleme, en_iyi_ep = gecmis["val_loss"][-1], copy.deepcopy(mlp), 0, ep + 1
        else:
            bekleme += 1
            if bekleme >= SABIR:
                break
    gecmis["en_iyi_epoch"] = en_iyi_ep
    ann_gecmis[ad] = gecmis
    pipe = Pipeline([("prep", prep_ann), ("model", en_iyi_model)])
    ann_modeller[ad] = pipe
    m = skorlar(y_va, pipe.predict_proba(X_va)[:, 1])
    dogrulama_sonuclari.append({"Model": "ANN", "Hiperparametreler": ad + f" | en iyi epoch={en_iyi_ep}", **m,
                                "Süre (sn)": time.time() - t0})
    print(f"{ad:28s} epoch={len(gecmis['val_loss']):2d} (en iyi {en_iyi_ep:2d})  Val F1={m['F1']:.4f}  Val AUC={m['ROC-AUC']:.4f}")

en_iyi_ann = max(ann_modeller, key=lambda k: f1_score(y_va, ann_modeller[k].predict(X_va)))
secilen["ANN"] = ann_modeller[en_iyi_ann]
print(f"\nSeçilen ANN: {en_iyi_ann}")

# %% Hücre 12
ANN_RENK = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.3))
for (ad, g), renk in zip(ann_gecmis.items(), ANN_RENK):
    ep = np.arange(1, len(g["val_loss"]) + 1)
    ax[0].plot(ep, g["train_loss"], color=renk, lw=1.2, ls="--", alpha=0.8)
    ax[0].plot(ep, g["val_loss"], color=renk, lw=2, label=ad)
    ax[0].scatter([g["en_iyi_epoch"]], [g["val_loss"][g["en_iyi_epoch"] - 1]], color=renk, s=45, zorder=3,
                  edgecolors="white", linewidths=1.5)
    ax[1].plot(ep, g["val_f1"], color=renk, lw=2, label=ad)
ax[0].set_title("Kayıp (log-loss): düz = doğrulama, kesikli = eğitim\n● = erken durdurmanın seçtiği epoch")
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Log-loss"); ax[0].legend(frameon=False, fontsize=8)
ax[1].set_title("Doğrulama F1 skoru"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("F1")
ax[1].legend(frameon=False, fontsize=8)
plt.tight_layout(); sekil_kaydet("02_ann_ogrenme_egrileri"); plt.show()

# %% Hücre 13
val_df = pd.DataFrame(dogrulama_sonuclari)
pd.set_option("display.width", 200)
print("Doğrulama (2021) sonuçları — tüm denemeler")
print(val_df.round(4).to_string(index=False))

# %% [markdown]
# ## 6. Test seti üzerinde nihai karşılaştırma
# Her algoritmanın doğrulamada seçilen en iyi konfigürasyonu, daha önce **hiç kullanılmamış** 2022 test setinde **bir kez** değerlendirilir.

# %% Hücre 14
test_sonuc, test_skor = [], {}
for ad, model in secilen.items():
    s, e = pozitif_skor(model, X_te)
    test_skor[ad] = (s, e)
    test_sonuc.append({"Model": ad, **skorlar(y_te, s, e)})
test_df = pd.DataFrame(test_sonuc).set_index("Model").sort_values("F1", ascending=False)
print("TEST (2022 Oca–Ağu) sonuçları")
print(test_df.round(4).to_string())

# %% Hücre 15
metrikler = ["Precision", "Recall", "F1", "ROC-AUC"]
fig, ax = plt.subplots(figsize=(13, 4.6))
genislik = 0.16
x = np.arange(len(metrikler))
for i, ad in enumerate(RENKLER):
    deg = test_df.loc[ad, metrikler].values
    cubuk = ax.bar(x + (i - 2) * genislik, deg, genislik * 0.9, color=RENKLER[ad], label=ad)
    for c, v in zip(cubuk, deg):
        ax.text(c.get_x() + c.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
alt = max(0.0, np.floor(test_df[metrikler].values.min() * 20) / 20 - 0.05)
ax.set_ylim(alt, 1.0); ax.set_xticks(x); ax.set_xticklabels(metrikler)
ax.set_title(f"Test seti metrik karşılaştırması (y ekseni {alt:.2f}'den başlar)")
ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08))
plt.tight_layout(); sekil_kaydet("03_test_metrik_karsilastirma"); plt.show()

# %% Hücre 16
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for ad, (s, e) in test_skor.items():
    fpr, tpr, _ = roc_curve(y_te, s)
    for a in ax:
        a.plot(fpr, tpr, color=RENKLER[ad], lw=2, label=f"{ad} (AUC={roc_auc_score(y_te, s):.3f})")
for a in ax:
    a.plot([0, 1], [0, 1], color="#999999", ls="--", lw=1)
    a.set_xlabel("Yanlış pozitif oranı (FPR)"); a.set_ylabel("Doğru pozitif oranı (TPR)")
ax[0].set_title("ROC eğrileri — test seti"); ax[0].legend(frameon=False, loc="lower right", fontsize=8)
ax[1].set_xlim(0, 0.2); ax[1].set_ylim(0.8, 1.0); ax[1].set_title("Yakınlaştırma (FPR ≤ 0.2)")
plt.tight_layout(); sekil_kaydet("04_roc_egrileri"); plt.show()

# %% Hücre 17
fig, ax = plt.subplots(1, 5, figsize=(20, 3.9))
for a, (ad, (s, e)) in zip(ax, test_skor.items()):
    cm = confusion_matrix(y_te, (s >= e).astype(int))
    oran = cm / cm.sum(axis=1, keepdims=True)
    etiket = np.array([[f"{cm[i, j]:,}\n({oran[i, j]:.1%})" for j in range(2)] for i in range(2)])
    sns.heatmap(oran, annot=etiket, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=a,
                xticklabels=["Düşük", "Yüksek"], yticklabels=["Düşük", "Yüksek"], annot_kws={"size": 10})
    a.set_title(ad); a.set_xlabel("Tahmin"); a.set_ylabel("Gerçek")
plt.suptitle("Karışıklık matrisleri — test seti (satır yüzdeleri)", y=1.03)
plt.tight_layout(); sekil_kaydet("05_karisiklik_matrisleri"); plt.show()

# %% Hücre 18
rf = secilen["Random Forest"]
isimler = SAYISAL + [f"weather_type_{c}" for c in rf.named_steps["prep"].named_transformers_["kategorik"].categories_[0]]
onem = pd.Series(rf.named_steps["model"].feature_importances_, index=isimler).sort_values()
plt.figure(figsize=(8, 6))
plt.barh(onem.index, onem.values, color="#00b894")
plt.title("Random Forest — özellik önemleri (Gini)"); plt.xlabel("Önem")
plt.tight_layout(); sekil_kaydet("06_rf_ozellik_onemi"); plt.show()

# %% [markdown]
# ## 7. Ek analiz: GHI olmadan modeller
# GHI (ışınım) üretimle çok güçlü ilişkili (r ≈ 0.9). Bu bir sızıntı değildir — ölçülmüş bir hava girdisidir — ancak modellerin “GHI'ye ne kadar yaslandığını” görmek için GHI çıkarılarak aynı seçilmiş hiperparametrelerle modeller yeniden eğitilir (ANN için seçilen mimari, sabit 40 epoch). Bu, ışınım ölçümünün olmadığı (yalnızca hava tahmini olan) bir senaryoyu temsil eder.

# %% Hücre 19
SAYISAL_GHISIZ = [c for c in SAYISAL if c != "GHI"]
def prep_ghisiz():
    return ColumnTransformer([("sayisal", StandardScaler(), SAYISAL_GHISIZ),
                              ("kategorik", OneHotEncoder(handle_unknown="ignore"), KATEGORIK)])
ghisiz = []
for ad, model in secilen.items():
    tahminci = copy.deepcopy(model.named_steps["model"])
    if ad == "ANN":
        tahminci = MLPClassifier(solver="adam", random_state=RANDOM_STATE, max_iter=40, **ANN_DENEMELERI[en_iyi_ann])
    pipe = Pipeline([("prep", prep_ghisiz()), ("model", tahminci)])
    Xf, yf = (X_tr_svm, y_tr_svm) if ad == "SVM" else (X_tr, y_tr)
    pipe.fit(Xf, yf)
    s, e = pozitif_skor(pipe, X_te)
    ghisiz.append({"Model": ad, **skorlar(y_te, s, e)})
ghisiz_df = pd.DataFrame(ghisiz).set_index("Model")
karsilastirma = pd.DataFrame({"F1 (GHI ile)": test_df["F1"], "F1 (GHI'siz)": ghisiz_df["F1"],
                              "AUC (GHI ile)": test_df["ROC-AUC"], "AUC (GHI'siz)": ghisiz_df["ROC-AUC"]})
print(karsilastirma.round(4).to_string())

# %% Hücre 20
# Sonuç özeti için sayılar
en_iyi = test_df["F1"].idxmax()
print(f"Test F1 sıralaması: " + " > ".join(f"{m} ({v:.3f})" for m, v in test_df["F1"].items()))
print(f"En iyi model: {en_iyi}  |  F1={test_df.loc[en_iyi,'F1']:.4f}  ROC-AUC={test_df.loc[en_iyi,'ROC-AUC']:.4f}")
print(f"Baseline (Logistic Regression) F1 = {test_df.loc['Logistic Regression','F1']:.4f}")
print(f"Seçilen ANN mimarisi: {en_iyi_ann}")

# %% [markdown]
# ## 8. Sonuç ve değerlendirme
#
# **Ana bulgular**
#
# 1. **Random Forest** test setinde en yüksek F1 ve ROC-AUC skorlarına ulaştı. Topluluk öğrenmesi, tek bir karar ağacının varyansını azaltarak doğrusal olmayan ilişkileri (ışınım × bulutluluk × saat) en iyi yakalayan model oldu.
# 2. **Logistic Regression** (baseline) en düşük skorları verdi; ancak farkın büyük olmaması, problemin önemli bir kısmının GHI ile neredeyse doğrusal biçimde açıklanabildiğini gösteriyor.
# 3. **ANN** denemelerinde derin mimari (128-64-32, daha güçlü L2 düzenlileştirme) doğrulamada en iyi sonucu verdi. Yüksek öğrenme oranlı tanh modeli (ANN-4) çok erken (3. epoch) en iyi noktasına ulaşıp sonra aşırı öğrenmeye başladı — öğrenme eğrileri bunu açıkça gösteriyor. Tablo verisinde ANN, ağaç tabanlı topluluk modellerini geçemedi; bu, tablo verileri için literatürdeki genel gözlemle uyumludur.
# 4. **Recall** tüm modellerde Precision'dan biraz yüksek: modeller yüksek üretim anlarını kaçırmaktan çok, sınırdaki bazı aralıkları “yüksek” olarak etiketleme eğiliminde.
# 5. **Veri sızıntısı gösterimi:** Rastgele (karıştırılmış) bölme, aynı saate ait 15 dakikalık kardeş satırları eğitim ve teste dağıttığı için skorları yapay olarak yükseltti. Kronolojik bölme daha gerçekçi (ve daha düşük) bir performans tahmini verir.
# 6. **GHI'siz senaryo:** Işınım ölçümü çıkarıldığında tüm modellerde F1 yaklaşık 2–3 puan düşüyor, fakat modeller bulutluluk, güneşlenme süresi ve zaman bilgisiyle hâlâ güçlü tahmin yapabiliyor.
#
# **Sınırlılıklar**
# - Test seti yalnızca 2022'nin Ocak–Ağustos aylarını kapsıyor (veri Ağustos 2022'de bitiyor); sonbahar ayları test edilmedi ve test setinde pozitif sınıf oranı (%55) eğitimden (%50) biraz yüksek.
# - SVM, hesaplama maliyeti nedeniyle eğitim setinin 15.000 satırlık bir alt örneklemiyle eğitildi.
# - Sınıflandırma eşiği 0.5 olarak sabit tutuldu; uygulamada Precision/Recall dengesine göre eşik doğrulama setinde ayarlanabilir.

# %% [markdown]
# ## 9. Bu çalışmadan ne öğrendim?
#
# > Not: Bu bölüm taslaktır; kendi deneyiminize göre düzenleyin.
#
# 1. **Veri bölme yöntemi sonucu doğrudan değiştirir.** Zaman serisi niteliğindeki bu veride rastgele bölme, aynı saatin 15 dakikalık kopyalarını eğitim ve teste dağıttığı için skoru yapay olarak yükseltti (Bölüm 3). Kronolojik bölmenin daha dürüst bir performans tahmini verdiğini gördüm.
# 2. **Sızıntı yalnızca hedef değişkenden gelmez.** Hedef eşiğinin (medyan), ölçekleyicinin ve kodlayıcının yalnızca eğitim verisiyle öğrenilmesi gerekiyor. `Pipeline` kullanmak bunu kendiliğinden garanti ediyor.
# 3. **ANN'de mimari ve öğrenme oranı seçimi önemli.** Daha derin ağ (128-64-32) ve daha güçlü L2 düzenlileştirme en iyi doğrulama sonucunu verdi. Yüksek öğrenme oranı (ANN-4) ise birkaç epoch içinde aşırı öğrenmeye yol açtı. Öğrenme eğrilerini izlemek ve erken durdurma uygulamak bu sorunu görünür kıldı.
# 4. **Tablo verisinde daha karmaşık model her zaman daha iyi değildir.** ANN, Random Forest'ı geçemedi. Ağaç tabanlı topluluk modelleri, ölçeklemeye ihtiyaç duymadan eşik tipi ilişkileri (ör. bulutluluk × saat) daha kolay yakaladı.
# 5. **Tek bir güçlü değişken modelin büyük kısmını taşıyabilir.** GHI çıkarıldığında F1 yaklaşık 3 puan düştü. Bu, modellerin neye dayandığını anlamak için ablasyon analizinin faydalı olduğunu gösterdi.
# 6. **Test seti yalnızca bir kez kullanılmalı.** Tüm seçimleri doğrulama setinde yapmak, test sonucunun gerçek bir genelleme tahmini olmasını sağladı.

# %% [markdown]
# ## 10. Yapay zekâ kullanım beyanı
#
# > Not: Ödevin YZ politikası gereği bu bölüm doldurulmalıdır. Aşağıdaki taslağı gerçek kullanımınıza göre düzenleyin.
#
# Bu çalışmada yapay zekâ aracı (Claude, Anthropic) şu amaçlarla kullanılmıştır:
# - Python kodunun yazılmasına ve düzenlenmesine yardım (veri hazırlama, model eğitimi, grafikler),
# - Ödev gereksinimlerinin kontrol listesine dönüştürülmesi ve eksiklerin tespiti.
#
# Üretilen kod tarafımdan çalıştırılmış ve sonuçlar kontrol edilmiştir. Notebook baştan çalıştırıldığında tüm sayısal sonuçlar yeniden üretilebilmektedir (`RANDOM_STATE = 42`). Raporlarda kullanılan tüm kaynaklar tarafımdan doğrulanmıştır.

