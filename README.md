---
title: Mulakat Simulatoru
sdk: docker
app_port: 8501
---

# Yapay Zekâ Destekli Mülakat Simülatörü

Canlı kamera, yüklenen video veya hazır demo üzerinden yüz ifadesini özgüven, stres, dayanıklılık ve göz teması metriklerine çeviren Streamlit koçluk uygulaması. Tanı koymaz. İşe alım kararı üretmez.

## Kurulum

Python 3.11 önerilir. Bu kopya Windows üzerinde Python 3.13 ile çalışacak şekilde gevşetilmiş sürümlerle doğrulandı (TensorFlow 2.21, MediaPipe 1.x varsa Face Landmarker, yoksa Haar).

```bash
cd interview-coach
python -m pip install -r requirements.txt
python scripts/make_demo.py
python -m pytest -q
python -m streamlit run app.py
```

Windows'ta `baslat.bat` aynı sunucuyu açar. Adres: http://localhost:8501

## Akış

Dört sekme vardır: Kurulum, Mülakat, Rapor, Model ve performans.

1. **Demo** ile başla. Beş soruluk, yaklaşık 150 saniyelik seri hızlandırılmış oynar. Stres seviyesinde her sorunun 25. saniyesinde baskı uyarısı çıkar.
2. İstersen kısa bir mp4/mov yükle (en çok 100 MB, 6 dakika) veya kamerayı aç. İkisi de onay kutusu olmadan başlamaz.
3. Rapor sekmesinde zaman çizgisi, koç cümleleri ve PDF indir.
4. Model sekmesinde metrikler ve Grad-CAM vardır. `models/emotion_model.keras` yoksa rozet **DEMO MODEL** olur; uygulama çökmez.

## Mimari

`src/questions.py` soru bankası, `src/face_analyzer.py` yüz ve bakış, `src/emotion_model.py` 7 sınıflı duygu dağılımı, `src/metrics_calculator.py` skorlar ve koç kuralları, `src/pdf_generator.py` iki sayfalık karne. Kamera analizi `recv` içinde yapılır; sonuçlar kuyrukla ana iş parçacığına gelir.

Eğitim:

```bash
python train_model.py --smoke
python train_model.py --data fer2013/ --epochs 15 --img 96
```

`--smoke` 50 sahte görüntüyle 1 epoch çalışır ve çıktıyı `models/smoke/` altına koyar. Gerçek FER-2013 eğitimi GPU üzerinde yapılmalıdır. Klasör yapısı `fer2013/train/<duygu>` ve `fer2013/test/<duygu>` şeklindedir. Duygu klasör adları: angry, disgust, fear, happy, neutral, sad, surprise.

## Gizlilik

Canlı görüntü ve video, analiz edilebilmesi için oturumun çalıştığı sunucuya gider. Kareler diske kalıcı yazılmaz, loglanmaz ve üçüncü bir servise gönderilmez. Yüklenen dosyanın geçici kopyası işlem bitince silinir. Tarayıcı oturumu kapanınca sonuçlar da gider. TURN sunucusu gerekirse `.streamlit/secrets.toml` içindeki `turn` kaydından okunur; bu dosya repoya konmaz.

## Bilinen sınırlar

FER-2013 etiketleri gürültülüdür; doğruluğun yüzde 65–70 bandında kalması bu veri kümesi için normaldir. Model ışığa, açıya ve kültürel ifade farklarına duyarlıdır. Göz teması bir bakış kestirimidir, niyet okumaz.

## Sunum sırası

1. Hazır demo ve rapor.
2. Varsa stres mülakatında kamera; 25. saniyedeki uyarı.
3. PDF indirme.
4. Model sekmesinde F1, karışıklık matrisi ve Grad-CAM.

## Docker

Hugging Face Space için Docker SDK kullanılır.

```bash
docker build -t mulakat .
docker run --rm -p 8501:8501 mulakat
```
