
# IoT Ağlarında Federe Öğrenme Tabanlı DDoS Saldırı Tespiti

## Projenin Amacı

Bu proje, CICIoT2023 veri seti kullanılarak IoT ağlarında
gerçekleşen DDoS saldırılarının federe öğrenme yöntemleriyle
tespit edilmesini amaçlamaktadır.

Proje kapsamında merkezi öğrenme yaklaşımı ile FedAvg ve
FedProx algoritmalarının performansları karşılaştırılacaktır.

Ayrıca IID ve Non-IID veri dağılımlarının model performansı,
eğitim süresi ve iletişim maliyeti üzerindeki etkileri
incelenecektir.

## Kullanılan Veri Seti

Projede CICIoT2023 veri setinden seçilen normal ağ trafiği
ve iki farklı DDoS saldırı türü kullanılmaktadır.

| Trafik Türü | Kayıt Sayısı |
|---|---:|
| Benign (Normal Trafik) | 129.832 |
| DDoS ICMP Flood | 261.484 |
| DDoS UDP Flood | 266.620 |
| Toplam | 657.936 |

- Özellik sayısı: 39
- Sınıflandırma yöntemi: İkili sınıflandırma
- Normal trafik etiketi: 0
- DDoS saldırı etiketi: 1

## Kullanılan Teknolojiler

- Python 3.10
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Microsoft Visual Studio
- Git ve GitHub

## Proje Klasör Yapısı

    Federated_DDos_Detection/
    ├── data/              # Veri setleri
    ├── src/               # Python kaynak kodları
    │   └── data_analysis.py
    ├── models/            # Eğitilmiş modeller
    ├── results/           # Deney sonuçları
    ├── plots/             # Analiz grafikleri
    ├── docs/              # Proje dokümantasyonu
    ├── requirements.txt   # Gerekli kütüphaneler
    ├── .gitignore
    └── README.md

## Veri Analizi Sonuçları

Veri setleri üzerinde gerçekleştirilen analizler sonucunda
aşağıdaki bulgular elde edilmiştir.

| Analiz | Sonuç |
|---|---:|
| Toplam kayıt sayısı | 657.936 |
| Özellik sayısı | 39 |
| Eksik değer sayısı | 26 |
| Sonsuz değer sayısı | 17 |
| Tekrar eden kayıt sayısı | 259.779 |
| Sabit sütun sayısı | 2 |
| Sınıf dengesizlik oranı | 4,07 |

Veri setinde Telnet ve SMTP sütunlarının sabit değerlerden
oluştuğu belirlenmiştir.

Normal trafik kayıtları toplam verinin %19,73'ünü,
DDoS saldırı kayıtları ise %80,27'sini oluşturmaktadır.

### Ağ Trafiği Türlerinin Dağılımı

![Trafik Dağılımı](plots/traffic_distribution.png)

### İkili Sınıf Dağılımı

![Sınıf Dağılımı](plots/binary_class_distribution.png)

### Tekrar Eden Kayıt Oranları

![Tekrar Eden Kayıtlar](plots/duplicate_ratios.png)

## Karşılaştırılacak Öğrenme Yöntemleri

- Merkezi Öğrenme (Centralized Learning)
- FedAvg - IID
- FedAvg - Non-IID
- FedProx - IID
- FedProx - Non-IID

## Performans Değerlendirme Metrikleri

- Doğruluk (Accuracy)
- Kesinlik (Precision)
- Duyarlılık (Recall)
- Macro-F1 Skoru
- Eğitim Süresi (Training Time)
- İletişim Maliyeti (Communication Overhead)
- Global İletişim Turu Sayısı (Global Rounds)

## Proje İlerleme Durumu

- [x] Python ve algoritma çalışmaları
- [x] Federe öğrenme literatür araştırması
- [x] Akademik makale ve tez incelemeleri
- [x] Geliştirme ortamının hazırlanması
- [x] CICIoT2023 veri setinin analizi
- [x] Veri kalitesinin incelenmesi
- [x] Verilerin etiketlenmesi ve birleştirilmesi
- [x] Veri analizi grafiklerinin oluşturulması
- [ ] Veri temizleme ve ön işleme
- [ ] Veri standardizasyonu
- [ ] Merkezi öğrenme modelinin oluşturulması
- [ ] Merkezi öğrenme modelinin eğitilmesi
- [ ] Federe öğrenme mimarisinin oluşturulması
- [ ] IID ve Non-IID veri dağılımlarının hazırlanması
- [ ] FedAvg algoritmasının geliştirilmesi
- [ ] FedAvg deneylerinin gerçekleştirilmesi
- [ ] FedProx algoritmasının geliştirilmesi
- [ ] FedProx deneylerinin gerçekleştirilmesi
- [ ] Performans sonuçlarının karşılaştırılması
- [ ] Proje sonuçlarının raporlanması

## Kurulum

Projenin çalıştırılması için Python 3.10 önerilmektedir.

Sanal ortam oluşturulması:

```powershell
python -m venv venv
```

Sanal ortamın etkinleştirilmesi:

```powershell
.\venv\Scripts\Activate.ps1
```

Gerekli kütüphanelerin yüklenmesi:

```powershell
python -m pip install -r requirements.txt
```

## Projenin Çalıştırılması

CICIoT2023 veri setinden aşağıdaki dosyalar temin edilerek
data klasörüne yerleştirilmelidir:

- BenignTraffic3.pcap.csv
- DDoS-ICMP_Flood3.pcap.csv
- DDoS-UDP_Flood18.pcap.csv

Veri analizi kodunun çalıştırılması:

```powershell
python src/data_analysis.py
```

Analiz sonucunda birleştirilmiş veri seti data klasörüne,
analiz grafikleri ise plots klasörüne kaydedilmektedir.

## Projenin Sınırlılıkları

Projenin mevcut aşamasında CICIoT2023 veri setinin tamamı
yerine seçilen üç veri dosyası kullanılmaktadır. Bu nedenle
elde edilecek sonuçlar tüm DDoS saldırı türlerine doğrudan
genellenemez.

Veri setleri büyük dosya boyutları nedeniyle GitHub
deposuna dahil edilmemiştir.

## Proje Durumu

Bu proje, bilgisayar mühendisliği staj çalışması kapsamında
geliştirilmektedir. Proje geliştirme süreci devam etmektedir.
