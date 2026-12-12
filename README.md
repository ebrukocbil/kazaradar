# 🚦 KazaRadar AI

**CCTV görüntülerinden derin öğrenme ile trafik kazası tespiti**

Trafik kamerası görüntülerinde kaza olup olmadığını sınıflandıran, kararını **Grad-CAM** ısı haritalarıyla
açıklayan ve videoları kare kare analiz eden bir derin öğrenme projesi. Arayüz **Streamlit** ile yazılmıştır.

---

## İçindekiler
1. [Proje yapısı](#1-proje-yapısı)
2. [Adım 1 — Modeli Colab'da eğitmek](#2-adım-1--modeli-colabda-eğitmek)
3. [Adım 2 — Uygulamayı bilgisayarda kurmak](#3-adım-2--uygulamayı-bilgisayarda-kurmak)
4. [Adım 3 — Gerçek dünya testi (ACCIDENT veri seti)](#4-adım-3--gerçek-dünya-testi-accident-veri-seti)
5. [Uygulamayı her seferinde açmak](#5-uygulamayı-her-seferinde-açmak)
6. [Değerlendirme ölçütleri](#6-değerlendirme-ölçütleri)
7. [Sık karşılaşılan sorunlar](#7-sık-karşılaşılan-sorunlar)

---

## 1. Proje yapısı

```
kazaradar/
├── app/                      Streamlit uygulaması
│   ├── main.py               Giriş noktası (menü, model seçimi)
│   ├── components/           Ortak arayüz parçaları (tema, kartlar) ve veri okuma
│   └── views/                10 sayfa: ana sayfa, veri, modeller, eğitim, performans, XAI, demolar, hakkında
├── src/                      Ortak Python kodu (notebook ve uygulama birlikte kullanır)
│   ├── config.py             Tüm ayarlar ve yollar
│   ├── data.py               Veri tarama, EDA, pHash ile benzer görüntü tespiti, grup korumalı bölme
│   ├── datasets.py           PyTorch veri kümeleri, ön işleme ve veri artırma
│   ├── models.py             Basit CNN, ResNet-50, EfficientNet-B0
│   ├── train.py              Eğitim döngüsü (iki aşamalı transfer learning, erken durdurma)
│   ├── evaluate.py           Metrikler (F1, ROC-AUC, PR-AUC, MCC, eşik analizi)
│   ├── explain.py            Grad-CAM ve Occlusion Sensitivity
│   ├── inference.py          Görüntü/video tahmini
│   └── plots.py              Rapor ve sunum grafikleri
├── notebooks/
│   └── egitim_colab.ipynb    Tüm eğitim hattı (Colab'da çalıştırılır)
├── scripts/
│   └── gercek_dunya_testi.py ACCIDENT veri setiyle dış test
├── artifacts/                Eğitim çıktıları (Colab'dan gelir: modeller, metrikler, grafikler)
├── archive/                  (isteğe bağlı) Elinizdeki ACCIDENT veri seti
├── docs/                     PDF rapor buraya (docs/rapor.pdf)
└── requirements.txt
```

---

## 2. Adım 1 — Modeli Colab'da eğitmek

### (Önerilen) Ek veri: ACCIDENT videolarından kare çıkarma
Kaggle veri seti yalnızca ~185 farklı sahne içerir. Sahne çeşitliliğini artırmak için elinizdeki
ACCIDENT veri setinden kazadan önceki ve sonraki kareler çıkarılır (bilgisayarınızda, ~10–20 dk):

```powershell
python scripts/accident_kare_cikar.py
```

Oluşan `accident_frames.zip` dosyasını Drive'daki proje klasörüne (`src` klasörünün yanına) yükleyin.
Notebook bu dosyayı bulursa otomatik olarak eğitim verisine ekler.

### Notebook'u çalıştırma

1. Bu `kazaradar` klasörünü **Google Drive → Drive'ım** ana dizinine yükleyin (klasörü sürükleyip bırakın).
   `archive` klasörünü **yüklemeyin**, çok büyük ve eğitimde kullanılmıyor.
2. Drive'da `kazaradar/notebooks/egitim_colab.ipynb` dosyasına çift tıklayın → **Google Colaboratory ile aç**.
3. Menüden **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
4. **Çalışma zamanı → Tümünü çalıştır**.
   - Drive erişim izni isteyecek → izin verin.
   - Kaggle girişi isterse: Kaggle → *Settings* → *API* → *Create New Token* ile aldığınız kullanıcı adı ve anahtarı girin.
5. Yaklaşık 20–40 dakika sonra son hücrede `✅ Bitti!` yazısı görünür.
   Drive'ınızda **`kazaradar_artifacts.zip`** dosyası oluşur.
6. Bu zip'i indirin ve içindeki `artifacts` klasörünü bilgisayarınızdaki proje klasörüne kopyalayın
   (var olan `artifacts` klasörünün yerine).

---

## 3. Adım 2 — Uygulamayı bilgisayarda kurmak

Gereksinim: **Python 3.10–3.12**. Proje klasöründe bir PowerShell açın:

```powershell
cd C:\Users\KULLANICI\Desktop\kazaradar
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> "running scripts is disabled" hatası alırsanız önce
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` komutunu çalıştırın.

Uygulamayı başlatın:

```powershell
streamlit run app/main.py
```

Tarayıcıda **http://localhost:8501** otomatik açılır.

---

## 4. Adım 3 — Gerçek dünya testi (ACCIDENT veri seti)

Elinizdeki `archive` klasörünü (içinde `metadata-real.csv` ve `real_videos` olan) proje köküne koyun:

```
kazaradar/
├── archive/
│   ├── metadata-real.csv
│   └── real_videos/
├── app/
...
```

Sonra (sanal ortam aktifken):

```powershell
python scripts/gercek_dunya_testi.py --n-videos 200
```

CPU'da birkaç dakika sürer. Sonuçlar uygulamadaki **Gerçek Dünya Testi** sayfasında görünür. Ayrıca
**Video Analizi** sayfasında ACCIDENT videolarını seçip gerçek kaza anıyla karşılaştırabilirsiniz.

---

## 5. Uygulamayı her seferinde açmak

```powershell
cd C:\Users\KULLANICI\Desktop\kazaradar
venv\Scripts\Activate.ps1
streamlit run app/main.py
```

Kapatmak için terminalde **Ctrl+C**.

---

## 6. Değerlendirme ölçütleri

| # | Ölçüt | Puan | Nerede? |
|---|---|---|---|
| 1 | Veri seti ve ön işleme | 10 | Notebook §3–6 · Uygulama: *Veri Seti ve Ön İşleme* |
| 2 | Model mimarisi ve yöntem seçimi | 15 | `src/models.py`, Notebook §9 · Uygulama: *Model Mimarileri* |
| 3 | Eğitim, hiperparametre, aşırı öğrenme | 15 | `src/train.py`, Notebook §7–9 · Uygulama: *Eğitim Süreci* |
| 4 | Performans metrikleri ve yorum | 10 | `src/evaluate.py`, Notebook §10–11 · Uygulama: *Performans*, *Gerçek Dünya Testi* |
| 5 | Açıklanabilirlik (XAI) | 5 | `src/explain.py`, Notebook §12 · Uygulama: *Açıklanabilirlik* |
| 6 | Kod, arayüz, PDF rapor | 5 | Tüm proje · `docs/rapor.pdf` |

---

## 7. Sık karşılaşılan sorunlar

| Sorun | Çözüm |
|---|---|
| Uygulamada "Henüz eğitilmiş model yok" | Colab'dan gelen `artifacts` klasörünü proje köküne kopyalayın. İçinde `models/*.pt` dosyaları olmalı. |
| Colab'da `No such file or directory: /content/drive/MyDrive/kazaradar` | Klasör Drive'ın ana dizininde değil veya adı farklı. Notebook'un ilk hücresindeki `PROJECT_DIR` yolunu düzeltin. |
| Colab'da "GPU bulunamadı" | Çalışma zamanı türünü T4 GPU yapıp **Çalışma zamanı → Yeniden başlat ve tümünü çalıştır**. |
| Kaggle 403 / giriş hatası | Kaggle hesabınızla veri seti sayfasını bir kez açıp kuralları kabul edin, sonra tekrar deneyin. |
| `streamlit` komutu bulunamadı | Sanal ortamı aktif edin (`venv\Scripts\Activate.ps1`). |
