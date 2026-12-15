# Telekom Müşteri Kaybı (Churn) Tahmin Sistemi

## 1. Proje Hakkında

Bu proje, telekomünikasyon sektöründe müşteri kaybı (Customer Churn) riskini analiz etmek ve tahmin etmek amacıyla geliştirilmiştir.

Sistem, müşteri bilgilerini PostgreSQL veritabanında saklar, SQL sorguları aracılığıyla verileri alır ve makine öğrenmesi algoritmaları kullanarak müşterilerin hizmetten ayrılma olasılığını tahmin eder.

Proje kapsamında PostgreSQL, Python, Flask REST API, Streamlit ve Scikit-learn teknolojileri birlikte kullanılmıştır.

## 2. Projenin Amacı

Telekomünikasyon şirketleri için müşteri kaybını önceden tahmin etmek önemli bir problemdir.

Bu projenin temel amaçları:

- Müşteri verilerini ilişkisel bir veritabanında saklamak.
- SQL sorguları ile verileri doğrudan veritabanından almak.
- Makine öğrenmesi modelleri kullanarak müşteri kaybını tahmin etmek.
- Modellerin performansını karşılaştırmak.
- Yeni müşteri profilleri için tahmin üretmek.
- Tahmin sonuçlarını tekrar PostgreSQL veritabanına kaydetmek.
- Sonuçları kullanıcı dostu bir web arayüzünde göstermek.

## 3. Kullanılan Teknolojiler

| Teknoloji | Kullanım Amacı |
|---|---|

| Python | Ana programlama dili |

| PostgreSQL | İlişkisel veritabanı |

| Flask | Backend ve REST API |

| Streamlit | Web arayüzü |

| Pandas | Veri işleme |

| NumPy | Sayısal işlemler |

| Scikit-learn | Makine öğrenmesi |

| Altair | Veri görselleştirme |

| Joblib | Eğitilmiş modellerin saklanması |

| Docker | Uygulamanın konteyner ortamında çalıştırılması |
| Swagger / Postman | API testleri |

## 4. Veri Seti

Projede IBM Telco Customer Churn veri seti kullanılmıştır.

- Toplam kayıt sayısı: 7.043
- Toplam sütun sayısı: 21
- Hedef değişken: `Churn`
- Sınıflar: `Yes` ve `No`

### Veri Ön İşleme

Veri setindeki `TotalCharges` sütunu sayısal veri tipine dönüştürülmüştür.

Sıfır aylık kullanım süresine sahip müşterilerden kaynaklanan 11 boş değer, ilgili müşterilerin toplam ücretinin sıfır olması nedeniyle `0.0` olarak doldurulmuştur.

Temizlenen veri PostgreSQL veritabanına aktarılmıştır.

## 5. Veritabanı Tasarımı

Veritabanının adı `telecom_churn` olarak belirlenmiştir.

Sistem aşağıdaki beş ana tablodan oluşmaktadır:

| Tablo | Açıklama |
|---|---|
| `customers` | Müşteri temel bilgilerini saklar. |
| `subscriptions` | Abonelik ve faturalandırma bilgilerini saklar. |
| `service_details` | Müşterilerin kullandığı telekomünikasyon hizmetlerini saklar. |
| `model_runs` | Model eğitim ve değerlendirme sonuçlarını saklar. |
| `churn_predictions` | Müşteri tahmin sonuçlarını saklar. |

Tablolar arasında Primary Key ve Foreign Key ilişkileri kullanılmıştır.

Ayrıca tahmin sorgularını desteklemek amacıyla birleşik bir veritabanı indeksi oluşturulmuştur.

## 6. Makine Öğrenmesi Süreci

Projede iki sınıflandırma algoritması kullanılmıştır:

1. Logistic Regression
2. Random Forest

İşlem aşamaları:

1. Müşteri verilerini PostgreSQL veritabanından SQL JOIN sorguları ile almak.
2. Verileri model eğitimine uygun hâle getirmek.
3. Eğitim ve test veri kümelerini oluşturmak.
4. İki makine öğrenmesi modelini eğitmek.
5. Modellerin performansını değerlendirmek.
6. Tahmin sonuçlarını ve model bilgilerini veritabanına kaydetmek.
7. Yeni müşteri profilleri için tahmin üretmek.

### Eğitim ve Test Verileri

- Eğitim verisi: 5.634 kayıt (%80)
- Test verisi: 1.409 kayıt (%20)
- Stratified train-test split yöntemi kullanılmıştır.

## 7. Model Performans Sonuçları

Modellerin aynı test veri kümesi üzerinde elde edilen sonuçları:

| Metrik | Logistic Regression | Random Forest |
|---|---:|---:|

| Accuracy | %73,95 | %77,50 |

| Precision | %50,60 | %56,64 |

| Recall | %78,61 | %64,97 |

| F1-score | %61,57 | %60,52 |

Random Forest modeli Accuracy ve Precision açısından daha yüksek sonuçlar elde etmiştir.

Logistic Regression modeli ise Recall açısından daha yüksek performans göstermiştir.

## 8. Sistem Mimarisi

Sistem üç temel katmandan oluşmaktadır:

**Frontend:** Streamlit kullanılarak kullanıcı arayüzü geliştirilmiştir.

**Backend:** Flask REST API, kullanıcı arayüzü ile veritabanı ve tahmin süreçleri arasındaki iletişimi sağlar.

**Veritabanı ve Makine Öğrenmesi:** PostgreSQL müşteri ve tahmin verilerini saklar. Scikit-learn modelleri müşteri kaybı tahmini üretir.

### Veri Akışı

PostgreSQL → SQL Sorguları → Veri Ön İşleme → Model Eğitimi → Model Değerlendirme → Tahmin Sonuçları → PostgreSQL → Flask REST API → Streamlit.

## 9. Proje Dosya Yapısı

# yapay zeka yaptı 
```text
Telecom_Churn_Project/
│
├── backend/
│   └── api.py
│
├── data/
│   ├── Telco-Customer-Churn.csv
│   └── Telco-Customer-Churn-cleaned.csv
│
├── models/
│   ├── logistic_regression.joblib
│   └── random_forest.joblib
│
├── results/
│   ├── model_metrics.json
│   └── test_predictions.csv
│
├── app.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
├── .dockerignore
│
├── inspect_dataset.py
├── prepare_data.py
├── test_db_connection.py
├── load_data_to_db.py
├── fetch_training_data.py
├── train_models.py
└── save_results_to_db.py
```

## 10. Docker ile Çalıştırma

### Gereksinimler

- Docker Desktop
- PostgreSQL
- Python bağımlılıkları
- Yerel ortam değişkenleri için `.env` dosyası

Mevcut Docker yapılandırması uygulamayı konteyner içerisinde çalıştırır ve önceden oluşturulmuş PostgreSQL konteynerine bağlanır.

### PostgreSQL Konteynerini Başlatma

```powershell
docker start postgres-db
```

### Uygulamayı Oluşturma ve Başlatma

Proje ana dizininde:

```powershell
docker compose up -d --build
```

### Uygulamaya Erişim

Streamlit:

`http://localhost:8501`

Flask REST API:

`http://localhost:5000`

Swagger UI:

`http://localhost:5000/api-docs/swagger-ui`

### Uygulamayı Durdurma

```powershell
docker compose down
```

Bu komut uygulama konteynerini durdurur. Ayrı olarak çalışan PostgreSQL konteynerini silmez.

## 11. API Testleri

API uç noktaları Swagger UI veya Postman üzerinden test edilebilir.

| HTTP Method | Endpoint | Açıklama |
|---|---|---|
| GET | `/api/health` | API ve veritabanı bağlantısını kontrol eder. |
| GET | `/api/models` | Kullanılabilir modelleri listeler. |
| GET | `/api/models/summary` | Seçilen modelin performans bilgilerini getirir. |
| GET | `/api/customers/high-risk` | Yüksek riskli müşterileri getirir. |
| GET | `/api/predictions/history` | Kayıtlı tahmin geçmişini getirir. |
| POST | `/api/predict` | Yeni müşteri profili için tahmin üretir. |

## 12. Risk Seviyeleri

Sistem, tahmin edilen müşteri kaybı olasılığına göre üç risk seviyesi kullanır:

- **High Risk:** Olasılık %70 veya üzerindedir.
- **Medium Risk:** Olasılık %40 veya üzerindedir ve %70'in altındadır.
- **Low Risk:** Olasılık %40'ın altındadır.

Tahmin sonuçları makine öğrenmesi modelinin hesapladığı olasılık değerleridir. Gelecekteki müşteri davranışını kesin olarak garanti etmez.

## 13. Projenin Sınırlılıkları

- Model performansı kullanılan veri setinin kalitesine bağlıdır.
- Geçmiş test sonuçları gelecekteki performansı garanti etmez.
- Tahmin edilen olasılıklar kesin müşteri davranışları değildir.
- Yeni müşterilerin gerçek hayatta hizmetten ayrılıp ayrılmadığı sistem tarafından otomatik olarak doğrulanmaz.

## 14. Sonuçççççççççççççççç

Bu proje kapsamında ilişkisel veritabanı yönetimi, SQL sorguları, veri ön işleme, makine öğrenmesi, REST API geliştirme ve web uygulaması teknolojileri tek bir sistemde birleştirilmiştir.

Geliştirilen sistem, PostgreSQL veritabanından alınan verilerle makine öğrenmesi modellerinin eğitilmesini, müşteri kaybı tahminlerinin üretilmesini ve sonuçların kullanıcı arayüzünde görüntülenmesini sağlamaktadır.

Proje, veritabanı ve makine öğrenmesi entegrasyonunu uygulamalı olarak göstermektedir.,,,
