"""Meslek ve seviyeye göre mülakat soruları."""

from __future__ import annotations

JOBS = [
    "Yapay Zeka Operatörlüğü",
    "Yazılım Mühendisliği",
    "Robotik ve Yapay Zeka",
]
LEVELS = ["Standart", "Stres"]
PRESSURE_AT = 25
PRESSURE_PROMPTS = [
    "Süre daralıyor: cevabını tek cümlede netleştir.",
    "Karşı taraf ikna olmadı. En güçlü kanıtını şimdi söyle.",
    "Bu kararın riski ne? Kısaca belirt.",
    "Daha kısa ol. Sonucu başa al.",
    "Bunu 30 saniyede savun.",
]


def _q(text: str, hint: str, duration: int) -> dict:
    return {"text": text, "hint": hint, "duration": duration}


QUESTIONS: dict[str, dict[str, list[dict]]] = {
    "Yapay Zeka Operatörlüğü": {
        "Standart": [
            _q(
                "Müşteri destek asistanı için sistem promptuna koyacağın ilk üç kural nedir?",
                "Kapsam, kaynak gösterme ve emin değilse durma kuralını ayır.",
                50,
            ),
            _q(
                "Modelin uydurma bir cevap ürettiğini nasıl fark eder, kullanıcıya nasıl söylersin?",
                "Belirtiyi ve kullanıcıya dönük cümleyi birlikte söyle.",
                55,
            ),
            _q(
                "Eğitim kayıtlarının bir kısmı eksik ve çelişkili. Veri kalitesini nasıl ölçersin?",
                "Örnek bir kontrol listesi ver: etiket, tekrar, kişisel veri.",
                50,
            ),
            _q(
                "Kişisel veri içeren bir isteği modele göndermeden önce hangi kontrolleri yaparsın?",
                "Maskeleme, saklama süresi ve amaç sınırını söyle.",
                45,
            ),
            _q(
                "Yayındaki bir asistanın hata oranını hangi metriklerle izlersin?",
                "En az bir kalite ve bir gecikme metriği seç.",
                50,
            ),
        ],
        "Stres": [
            _q(
                "Üretimdeki bot az önce yanlış bir hukuki bilgi verdi. İlk müdahaleni kısaca savun.",
                "Önce kullanıcıyı durdur, sonra kaynağı kapat.",
                45,
            ),
            _q(
                "Yönetici, doğruluğu düşüren promptu hemen yayına almanı istiyor. Nasıl itiraz edersin?",
                "Riski tek cümlede, alternatifi ikinci cümlede söyle.",
                50,
            ),
            _q(
                "Verinin beşte biri etiketsiz ve birbiriyle çelişiyor. Yarına sürüm çıkacak. Planın ne?",
                "Ne atılacağını ve neyin insan onayına kalacağını ayır.",
                55,
            ),
            _q(
                "Kullanıcıya sohbetin saklanmadığı söylenmiş ama loglar duruyor. Bunu nasıl açıklarsın?",
                "Şeffaflık ve düzeltme adımını birlikte söyle.",
                50,
            ),
            _q(
                "İki paydaş tam tersi talimat verdi. Hangisini neden reddettiğini şimdi söyle.",
                "Tek bir karar ver; ortayı bulmaya çalışma.",
                45,
            ),
        ],
    },
    "Yazılım Mühendisliği": {
        "Standart": [
            _q(
                "Milyon satırlık bir kayıtta tekrar eden kullanıcıları nasıl bulursun? Karmaşıklığını söyle.",
                "Bellek ve süre maliyetini birlikte belirt.",
                50,
            ),
            _q(
                "Ani trafik artışı yaşayan bir sipariş servisini nasıl bölersin?",
                "Darboğaz, kuyruk ve başarısız istek senaryosunu ayır.",
                60,
            ),
            _q(
                "Üretimde yalnızca bazı kullanıcılarda görülen bir hatayı nasıl ayıklarsın?",
                "Log, tekrar üretme ve geri alma adımlarını sırala.",
                55,
            ),
            _q(
                "Yayın sırasında hata oranı yükseldi. İlk on dakikada ne yaparsın?",
                "Kullanıcı etkisini sınırlayan tek bir hamle seç.",
                45,
            ),
            _q(
                "Kod incelemesinde performansı kötü bir döngü gördün. Yazara ne sorarsın?",
                "Ölçüm istemeden yalnızca fikrini söyleme.",
                45,
            ),
        ],
        "Stres": [
            _q(
                "Ödeme servisi beş dakikadır hata veriyor. Müşteri hattı dolu. İlk kararını savun.",
                "Geri alma mı, yama mı? Tekini seç.",
                45,
            ),
            _q(
                "Meslektaşın senin değişikliğinin kesintiyi başlattığını söylüyor. 30 saniyede yanıtla.",
                "Suçlama yok. Kanıt ve sonraki adım söyle.",
                50,
            ),
            _q(
                "Tasarımın eksik. Yarın demo var ve gereksinim az önce değişti. Kapsamı nasıl kesersin?",
                "Demo dışı kalanı açıkça listele.",
                55,
            ),
            _q(
                "Testler geçiyor ama üretim yavaş. Baskı altındayken ilk bakacağın yer neresi?",
                "Tek bir ölçüm noktası söyle.",
                45,
            ),
            _q(
                "İki doğru görünen çözüm var, birini şimdi eleyeceksin. Hangisi ve neden?",
                "Geri dönüş maliyeti yüksek olanı ele.",
                50,
            ),
        ],
    },
    "Robotik ve Yapay Zeka": {
        "Standart": [
            _q(
                "Kamera ve lidar aynı engeli farklı yerde görüyor. Sensör füzyonunda neyi esas alırsın?",
                "Hangi sensörün hangi koşulda güvenilir olduğunu söyle.",
                55,
            ),
            _q(
                "Otonom bir aracın belirsiz bir yayayı gördüğünde durma kararı nasıl verilmeli?",
                "Yanlış alarm ile kaçırılan engeli karşılaştır.",
                60,
            ),
            _q(
                "Kontrol döngüsü yetişmiyor. Gerçek zamanlı sistemde ilk neyi kısarsın?",
                "Algı, planlama ve sürme sürelerini ayır.",
                50,
            ),
            _q(
                "Motor sürücüsü ile yazılım arasındaki gecikme kararsız. Entegrasyonda neyi ölçersin?",
                "Zaman damgası ve kayıp paket aklına gelsin.",
                50,
            ),
            _q(
                "Saha testinde robot yalnızca akşam ışığında şeridi kaçırıyor. Nasıl yaklaşırsın?",
                "Veriyi ışık koşuluna göre ayır.",
                45,
            ),
        ],
        "Stres": [
            _q(
                "Demo sırasında robot engelin içinden geçecek gibi davrandı. Şimdi ne yaparsın?",
                "Önce güvenli duruş, sonra neden.",
                45,
            ),
            _q(
                "Donanım ekibi sensörün sağlam dedi, sen yanlış ölçüm görüyorsun. Savunmanı kısalt.",
                "Tek bir karşılaştırma deneyi öner.",
                50,
            ),
            _q(
                "Kontrol döngüsü 20 ms bütçesini aşıyor ve yarın teslim var. Neyi kapatırsın?",
                "Güvenlik döngüsünü kapatma.",
                55,
            ),
            _q(
                "İki sensör çelişiyor ve araç hareket halinde. Hangi sinyali yok sayarsın?",
                "Kararı ve geri dönüş şartını söyle.",
                45,
            ),
            _q(
                "Yazılım hazır, mekanik parça geç geldi. Entegrasyonu nasıl daraltırsın?",
                "Sahte sensör ile gerçek sürüşü ayır.",
                50,
            ),
        ],
    },
}
