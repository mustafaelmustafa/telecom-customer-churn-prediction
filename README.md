# Telekom Müşteri Kaybı (Churn) Tahmin Sistemi

**Ders:** Veritabanı ve Makine Öğrenmesi Entegrasyonu
**Hazırlayan:** Mustafa El Mustafa (240404941)

Bu projede bir telekom şirketinin müşterilerinden hangilerinin şirketten ayrılabileceğini tahmin eden bir sistem geliştirdim. Veriyi PostgreSQL veritabanında saklıyorum. Makine öğrenmesi modeli bu veriyi CSV dosyasından değil, doğrudan veritabanından SQL sorgusuyla alıyor. Modelin ürettiği sonuçlar da yeniden PostgreSQL'e kaydediliyor ve web arayüzünde oradan okunarak gösteriliyor. Böylece veritabanı ile model arasında iki yönlü bir veri akışı kurmuş oldum.

Seçtiğim senaryo: PostgreSQL üzerinden çekilen veri ile sınıflandırma modeli geliştirilmesi (müşteri risk sınıflandırması).

- Medium yazısı: https://medium.com/@240404941/telekom-m%C3%BC%C5%9Fteri-kayb%C4%B1n%C4%B1-tahmin-etmek-postgresql-ile-makine-%C3%B6%C4%9Frenmesini-birle%C5%9Ftirdi%C4%9Fim-ders-projesi-66088c34acf6

- Demo videosu: (https://youtu.be/jq21ZgPj6Dc)

## Veri seti

Kaggle'daki [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) veri setini kullandım. Veri setinde 7.043 müşteri ve 21 sütun var. Hedef sütun `Churn`: müşterinin ayrılıp ayrılmadığını gösteriyor. Müşterilerin 1.869'u (%26,5) ayrılmış, 5.174'ü kalmış.

## Sistem mimarisi

Sistem tek bir makinede çalışıyor ve dört parçadan oluşuyor:

1. **PostgreSQL:** müşteri verisini ve model sonuçlarını saklar.
2. **Eğitim betiği (`train_models.py`):** veriyi SQL ile çeker, modelleri eğitir ve sonuçları veritabanına yazar.
3. **Flask REST API (port 5000):** veritabanından sonuçları okur ve yeni müşteri için tahmin üretir.
4. **Streamlit arayüzü (port 8501):** API'ye HTTP/JSON ile istek atar ve sonuçları gösterir.

Arayüz veritabanına doğrudan bağlanmaz. Bütün istekler API üzerinden gider, API de PostgreSQL'e SQL ile bağlanır. API ve arayüz aynı Docker konteynerinde çalışır.

![Mimari diyagram](diagrams/architecture.png)

## Projede gösterilen adımlar

### 1. Verinin veritabanında saklanması

Kaggle dosyasındaki 21 sütunu normalizasyon için üç tabloya ayırdım. Her tablo tek bir konuyu tutuyor ve hepsi `customer_id` ile birbirine 1:1 bağlı:

- `customers`: cinsiyet, yaş grubu, partner ve bakmakla yükümlü olduğu kişi bilgisi
- `subscriptions`: sözleşme tipi, abonelik süresi, ödeme yöntemi, ücretler ve hedef sütun `churn`
- `service_details`: telefon, internet ve ek hizmetler

Model sonuçları için üç tablo daha var:

- `model_runs`: her eğitimin metrikleri ve süreleri
- `churn_predictions`: test setindeki her müşteri için modelin tahmini ve olasılığı
- `live_customer_predictions`: web arayüzünden girilen yeni müşterilerin tahminleri

Tablolarda primary key, foreign key ve CHECK kısıtları kullandım. Örneğin `churn` sütunu sadece `Yes` veya `No` olabilir. API'nin sık kullandığı sorgular için üç indeks ekledim. Tüm tanımlar `sql/schema.sql` dosyasında.

![ER diyagramı](diagrams/er_diagram.png)

### 2. Verinin model için çekilmesi

`train_models.py`, üç tabloyu JOIN ile birleştiren SQL sorgusunu çalıştırıyor ve her müşteri için tek bir satır elde ediyor. Sorgu `sql/training_query.sql` dosyasında. CSV dosyası sadece verinin bir kez veritabanına aktarılması için kullanıldı.

### 3. Veri ön işleme

- Metin sütunlarındaki boşlukları temizledim.
- `TotalCharges` sütununu sayıya çevirdim. Abonelik süresi 0 ay olan 11 müşteride bu değer boştu, bu yüzden 0 yaptım.
- Metin sütunlarını `OneHotEncoder` ile sayısal hale getirdim.
- Logistic Regression için sayısal sütunları `StandardScaler` ile ölçekledim. Random Forest ölçeklemeye ihtiyaç duymadığı için orada kullanmadım.

### 4. Kullanılan algoritmalar

Logistic Regression ve Random Forest kullandım. Logistic Regression basit ve yorumlanabilir bir temel model. Random Forest ise değişkenler arasındaki doğrusal olmayan ilişkileri yakalayabiliyor. Ayrılan müşteriler daha az olduğu için iki modelde de `class_weight="balanced"` kullandım.

### 5. Modelin eğitilmesi ve test edilmesi

Verinin %80'iyle (5.634 müşteri) eğittim, %20'siyle (1.409 müşteri) test ettim. Ayırımı stratified yaptım, yani iki tarafta da ayrılan müşteri oranı aynı. `random_state=42` kullandığım için sonuçlar her çalıştırmada aynı çıkıyor.

| Metrik | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | %73,95 | %77,50 |
| Precision | %50,60 | %56,64 |
| Recall | %78,61 | %64,97 |
| F1-score | %61,57 | %60,52 |

Random Forest'ın accuracy değeri daha yüksek. Logistic Regression ise gerçekten ayrılan müşterilerin daha fazlasını yakalıyor (recall %78,6). Bir şirket için ayrılacak müşteriyi kaçırmak daha maliyetli olduğundan bu problemde recall daha önemli.

### 6. Sonuçların sistemde gösterilmesi

Eğitim bittiğinde metrikler `model_runs` tablosuna, test tahminleri `churn_predictions` tablosuna yazılıyor. Bu kayıtlar tek bir transaction içinde yapılıyor: ya hepsi kaydediliyor ya hiçbiri. Web arayüzü bu sonuçları API üzerinden veritabanından okuyor. Arayüzden yeni bir müşteri girildiğinde API tahmini yapıyor ve sonucu `live_customer_predictions` tablosuna kaydediyor.

## Veri yapısının işlem süresine etkisi

`benchmark_data_structure.py` ile aynı 7.043 satırı üç farklı yapıdan okuyup PostgreSQL'in çalışma süresini ölçtüm:

| Veri yapısı | Ortalama süre | Model doğruluğu |
|---|---:|---|
| Normalize yapı (3 tablo JOIN) | ~13,6 ms | aynı |
| Tek düz tablo | ~5,8 ms | aynı |
| Materialized view | ~5,9 ms | aynı |

Normalize yapıda JOIN olduğu için sorgu daha yavaş, ama fark birkaç milisaniye. Model aynı veriyi gördüğü için doğruluk değişmiyor. Yani veri yapısı bu projede modelin performansını değil, sadece veri okuma süresini etkiliyor.

## Kurulum ve çalıştırma

Gerekenler: Python 3.13, PostgreSQL 16, Docker Desktop.

1. `.env.example` dosyasını `.env` olarak kopyalayıp kendi PostgreSQL bilgilerinizi yazın. `.env` dosyası şifre içerdiği için GitHub'a yüklenmiyor.

2. Python ortamını kurun:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

3. Veritabanını hazırlayın ve modeli eğitin:

```bash
python test_db_connection.py
python setup_database.py
python prepare_data.py
python load_data_to_db.py
python train_models.py
python benchmark_data_structure.py
```

`load_data_to_db.py` sadece boş bir veritabanında bir kez çalıştırılmalı.

4. Uygulamayı Docker ile başlatın. PostgreSQL bilgisayarda 5432 portunda çalışıyor olmalı; konteyner ona `host.docker.internal` adresiyle bağlanıyor.

```bash
docker compose up --build
```

- Web arayüzü: http://localhost:8501
- API: http://localhost:5000/api
- Swagger dokümantasyonu: http://localhost:5000/api-docs/swagger-ui

Durdurmak için `Ctrl + C` veya `docker compose down`. Model yeniden eğitildiğinde yeni model dosyalarının konteynere girmesi için `docker compose up --build` tekrar çalıştırılmalı.

## Dosyalar

- `sql/schema.sql`: tablolar, kısıtlar ve indeksler
- `sql/training_query.sql`: modelin kullandığı JOIN sorgusu
- `db_config.py`: bütün betiklerin kullandığı ortak veritabanı bağlantısı
- `prepare_data.py`: veri temizleme
- `setup_database.py`: tabloları oluşturma
- `load_data_to_db.py`: veriyi PostgreSQL'e aktarma
- `fetch_training_data.py`: SQL ile veri çekmeyi test etme
- `train_models.py`: eğitim, test ve sonuçları veritabanına yazma
- `benchmark_data_structure.py`: veri yapısı süre ölçümü
- `backend/api.py`: Flask REST API
- `app.py`: Streamlit web arayüzü
- `diagrams/`: mimari diyagram ve ER diyagramı
- `Dockerfile`, `docker-compose.yml`: Docker kurulumu

## Sınırlılıklar ve geliştirme önerileri

Veri seti küçük ve tek bir zamana ait. Precision değerleri düşük, yani modeller bazı müşteriler için yanlış alarm veriyor. İleride hiperparametre ayarı (GridSearchCV) yapılabilir, yeni veri geldikçe model otomatik olarak yeniden eğitilebilir ve PostgreSQL de Docker Compose'a eklenebilir. Sistem şu an tek makinede çalışıyor; daha büyük veri için okuma replikaları ve tablo bölümleme (partitioning) kullanılabilir.
