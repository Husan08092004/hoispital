# Klinika tashriflari hisoblagichi

Bu dastur kamera orqali klinikaga **kirgan va chiqqan odamlarni sanaydi** va natijani saytda ko'rsatadi. Har bir odam uchun quyidagilar aniqlanadi:
- **jinsi** (erkak yoki ayol);
- kun davomida **necha marta kelgani**;
- u **xodimmi yoki tashrifchimi**.

Dastur to'liq shu kompyuterda ishlaydi, internet talab qilmaydi.

---

## 1. Qanday ishlaydi

```
Hikvision kamera ──RTSP──► Kadr o'quvchi ──► YOLO11s (odamni topish)
                                              │
                                              ▼
                                        BoT-SORT (har bir odamga raqam berib kuzatish)
                                              │
                         ┌────────────────────┴────────────────────┐
                         ▼                                         ▼
               Chiziqdan o'tdimi?                         Yuz (YuNet) ─► Jins (InsightFace)
               ──► "Kirdi" / "Chiqdi"                                └─► Yuz izi (SFace)
                         │                                                   │
                         └──────────────► SQLite baza ◄──────────────────────┘
                                              │
                                              ▼
                                   Sayt: http://127.0.0.1:8080
```

1. **Kamera.** Kadrlar alohida oqimda o'qiladi va har doim eng oxirgi kadr olinadi, shuning uchun video kechikmaydi.
2. **Odamni topish.** YOLO11s modeli kadrdagi odamlarni topadi.
3. **Kuzatish.** BoT-SORT algoritmi har bir odamga raqam beradi (#1, #2...) va uni harakati hamda tashqi ko'rinishi bo'yicha kuzatib boradi.
4. **Eshikni avtomatik aniqlash** ([counting.py](counting.py), `DoorLearner`). Dastur odamlar kadrda **qayerda paydo bo'lib, qayerda g'oyib bo'lishini** kuzatadi. Ikkalasi eng ko'p to'plangan joy eshik deb olinadi.
   - Faqat haqiqatan yurgan odamlar hisobga olinadi. Quyidagilar tashlab yuboriladi:
     - o'tirgan yoki joyida turgan odamlar (kam harakat);
     - 8 kadrdan kam ko'ringanlar;
     - kadr chetidan chiqib ketganlar;
     - kameraga juda yaqin kelganlar.
   - Eshik topilishi uchun taxminan **6 marta kirish va 6 marta chiqish** kuzatilishi kerak.
   - **O'rganish paytida o'tganlar yo'qolmaydi:** eshik topilgach, ular statistikaga **asl vaqti bilan** qo'shiladi. Bu oxirgi 3 soat va 500 ta yo'l uchun ishlaydi.
   - O'rganilgan ma'lumot `data/door_learning.json` faylida saqlanadi. Dastur qayta ishga tushganda qaytadan o'rganish shart emas.
   - **Kamera surilsa**, eshik o'rni o'zi qayta aniqlanadi. Buning uchun oxirgi 400 ta kuzatuv ishlatiladi.
   - Xohlasangiz, eshikni **qo'lda** ham belgilash mumkin (4-bo'lim).
5. **Sanash** ([counting.py](counting.py), `DoorZoneCounter`). Kamera xona **ichida** turib, **eshikka qaragan**. Odamning joyi uning **oyog'i** (ramkasining pastki o'rtasi) bo'yicha aniqlanadi. Eshikda turgan odamning oyog'i ostonada bo'ladi, xonaga kirib kameraga yaqinlashgan sari esa tasvirda pastga tushadi. Shu sababli eshikdan to'g'ri kameraga qarab yurgan odam ham to'g'ri sanaladi.
   - **Kirdi:** odam eshik ramkasida paydo bo'ldi va xona ichiga yurdi.
   - **Chiqdi:** xonada ko'ringan odam eshik ramkasiga borib, o'sha yerda g'oyib bo'ldi (eshikdan chiqib ketdi).

   Quyidagilar **sanalmaydi**:
   - Eshik oldidan o'tib ketgan odam (xona → eshik oldi → xona).
   - Eshik oldiga kelib, ichkariga kirmay orqaga ketgan odam.
   - Kamera oldidan o'tib, eshikni to'sib qo'ygan odam. Uning ramkasi eshikdan 1.5 barobardan ko'proq baland bo'ladi, shu bo'yicha ajratiladi.

   Noto'g'ri sanashdan himoya:
   - **Kamida 3 kadr:** shuncha kadrda ko'rinmagan narsa (soya, tasodifiy aniqlash) sanalmaydi.
   - **O'lik zona:** eshik ramkasi atrofida kadrning 4% kengligidagi zona bor. Eshik chetida turgan odam qayta-qayta sanalmaydi.
   - **Tasdiqlash:** odam yangi zonada ketma-ket kamida 2 kadr ko'ringandagina o'tish hisoblanadi.
   - **Qaytish:** odam kirib, 5 soniya ichida yana chiqib ketsa, "Kirdi" **bekor qilinadi**.
   - **2 soniya:** bir odam bir yo'nalishda 2 soniya ichida ikki marta sanalmaydi.
   - **Eshikda kuzatuv uzilsa:** eshik ichida track raqami almashib qolsa ham, odam bir marta sanaladi.
6. **Yuz.** Yuz faqat odamning bosh qismidan qidiriladi, bu tezroq. Kameraga to'g'ri qaragan va yetarlicha katta yuzlardan:
   - **jins** aniqlanadi. Kamida 3 kadr natijasi jamlanadi va qaror faqat 70%+ ishonch bo'lsa qilinadi, aks holda "Noma'lum" qoladi;
   - **yuz izi** (128 ta sondan iborat vektor) olinadi. U bilan odam xodimlar ro'yxati va bugungi tashrifchilar bilan solishtiriladi.
7. **Kechikib ko'ringan yuz.** Chiziqdan o'tgandan keyin 6 soniya ichida yuz ko'rinsa ham, jinsi va kimligi o'sha hodisaga yoziladi.

---

## 2. Ishga tushirish

**Oson yo'l:** [start.bat](start.bat) faylini ikki marta bosing. Brauzerda sayt o'zi ochiladi.

**Qo'lda:**
```
cd C:\Users\user\Desktop\hoispital
python app.py
```
Keyin brauzerda **http://127.0.0.1:8080** ni oching.

To'xtatish uchun oynada `Ctrl+C` bosing yoki oynani yoping.

> Dastur ishga tushganda modellar 10–20 soniya yuklanadi. Shu vaqt ichida saytda "Kamera ochilmoqda..." yozuvi turadi.

### Telegram bot uchun sozlash (bemorlarni ro'yxatdan o'tkazish)

`.env.example` faylidan nusxa olib `.env` nomi bilan saqlang, keyin [@BotFather](https://t.me/BotFather)'dan olingan tokenni yozing:
```
TELEGRAM_BOT_TOKEN=...
```
`.env` fayli `.gitignore`'da — hech qachon git'ga qo'shilmaydi. Token bo'lmasa dastur baribir ishlaydi, faqat Telegram bot o'chirilgan bo'ladi (konsolda shu haqida yoziladi). Batafsil: [11-bo'lim](#11-bemorlar-qr--telegram-bot).

---

## 3. Sayt

Saytda 4 ta bo'lim (tab) bor: **Statistika**, **Kirish / Chiqish**, **Xodimlar**, **Kamera**.

| Bo'lim | Nima ko'rsatadi |
|---|---|
| **Kirdi** | Bugun kirgan tashrifchilar soni (xodimlarsiz), tagida jinsi bo'yicha: Erkak · Ayol · Noma'lum |
| **Chiqdi** | Bugun chiqqan tashrifchilar soni va jinsi bo'yicha |
| **Noyob tashrifchilar** | Necha xil odam kelgani. Bir odam 3 marta kirsa ham 1 ta hisoblanadi. Tagida qayta kirishlar soni. |
| **Hozir ichkarida** | Hamma kirganlardan hamma chiqqanlar ayirmasi, tagida hozir kadrda ko'rinayotganlar soni |
| **Xodimlar** | Xodimlar necha marta kirgani va chiqqani |
| **Jonli kamera** | Video: odamlar ramkasi, raqami, jinsi va xodim ismi. Odam kirganda yoki chiqqanda uning ustida "KIRDI" yoki "CHIQDI" yozuvi chiqadi. ESHIK ramkasi videoda **ko'rinmaydi**, lekin kirish-chiqish shu joyda hisoblanadi. Holat qatorida eshik qanday aniqlangani yoziladi. |
| **Soatlar bo'yicha** | Har soatda nechta odam kirgani (yashil) va chiqqani (ko'k). Ustunga sichqonchani olib borsangiz, aniq son chiqadi. |
| **Oxirgi hodisalar** | Oxirgi 25 ta hodisa: vaqt, kirdi yoki chiqdi, kim, jinsi |
| **Kirish / Chiqish** bo'limi | Eshikni video ustida belgilash va test qilish (4-bo'limga qarang) |
| **Xodimlar** bo'limi | Xodim qo'shish va o'chirish |
| **Kamera** bo'limi | Kamera manbasi (`0` yoki RTSP manzil) |
| **Sana** (yuqorida) | Oldingi kunlar statistikasini ko'rish |

Ranglar: **yashil** = kirdi, **ko'k** = chiqdi, **qizil** = faqat xato.

Sayt har 2 soniyada o'zi yangilanadi.

### "Kim" ustunidagi yozuvlar

| Yozuv | Ma'nosi |
|---|---|
| `Xodim: Ali` | Yuzi xodimlar ro'yxatidagi odamga mos keldi |
| `Tashrifchi #5` | Bugun birinchi marta kelgan odam |
| `Tashrifchi #5 (2-marta)` | Shu odam bugun ikkinchi marta kirdi |
| `Yuzi ko'rinmadi` | Yuz kameraga ko'rinmadi: orqasi bilan o'tdi, niqob yoki qalpoq kiygan, yoki uzoqda edi |

---

## 4. Kamerani o'rnatish va sozlash

### Kamerani joylashtirish
- Kamera xona **ichida**, **eshik ro'parasida, biroz yuqorida** tursin. Eshik videoda to'liq ko'rinsin, kirayotgan odamlarning **yuzi** kameraga qarab kelsin.
- Yorug'lik **yuzga** tushsin. Odamning orqasida deraza yoki yorqin chiroq bo'lmasin, aks holda yuz qorong'i chiqadi.
- Kameradan eshikgacha 2–5 metr bo'lgani yaxshi. Uzoqroq bo'lsa, yuzlar kichik chiqib, aniqlik pasayadi.

### Kirish va chiqishni sozlash ("Kirish / Chiqish" bo'limi)
Texnik bilim kerak emas: hammasi videoning ustida, sichqoncha bilan qilinadi.

**Eshik qanday aniqlansin?** Bo'limning yuqorisida tanlanadi:
- **Avtomatik** (tavsiya etiladi, standart). Hech narsa qilish shart emas.
  - Ekranda "Eshik o'rganilmoqda… N%" degan progress ko'rinadi.
  - Tezlashtirish uchun bir-ikki kishi eshikdan bir necha marta kirib-chiqsin.
  - Eshik topilgach, ramka o'zi paydo bo'ladi.
  - **"Qaytadan o'rganish"** tugmasi o'rganishni boshidan boshlaydi.
- **Qo'lda.** Ramkani o'zingiz qo'yasiz. Bu eshik kadr chetida bo'lsa yoki avtomatik aniqlash noto'g'ri chiqsa kerak bo'ladi.
- Avtomatik topilgan ramkani sudrab to'g'rilab saqlasangiz, u **qo'lda** rejimga o'tadi.

ESHIK ramkasi standart holatda videoda **ko'rinmaydi**, kirish-chiqish esa baribir shu joyda hisoblanadi. Ramkani tekshirish yoki to'g'rilash uchun **"Ramkani videoda ko'rsatish"** belgisini qo'ying. Bu tanlov brauzerda eslab qolinadi. "Qo'lda" rejimga o'tilganda ramka avtomatik ko'rsatiladi.

Ramkani qo'lda belgilash yoki to'g'rilash:

1. **Eshikni belgilang.**
   - Videodagi oq punktir **ESHIK** ramkasini ichidan ushlab, eshik ustiga **suring**.
   - Ramkaning **pastki cheti eshik ostonasida** bo'lsin: odamning joyi oyog'i bo'yicha aniqlanadi.
   - Burchaklaridagi doirachalarni tortib, ramkani eshik o'lchamiga moslang. Eshik o'rni poldan tepasigacha ramka ichida bo'lsin, lekin ramka eshikdan ancha katta bo'lmasin.
   - Klaviatura bilan ham bo'ladi: doirachani `Tab` bilan tanlab, strelkalar bilan suring (`Shift` bilan tezroq).
   - Kirish yoki chiqish tomonini tanlash **shart emas**: eshikdan kirgan odam Kirdi, eshikdan chiqqan odam Chiqdi bo'ladi.
2. **"▶ Test qilish"** ni bosing va eshikdan kirib-chiqib ko'ring.
   - Videoda va ro'yxatda **"✓ Kirdi"** yoki **"✓ Chiqdi"** chiqadi. Kirib, darhol chiqib ketsangiz, "↺ Kirib, darhol chiqdi — hisoblanmadi" chiqadi.
   - "Chiqdi" odam eshikda g'oyib bo'lganidan taxminan 1 soniya keyin chiqadi.
   - Test **saqlanmagan** ramka bilan ishlaydi, ramkani test paytida ham surish mumkin.
   - Test vaqtida **statistika yozilmaydi**. Test 3 daqiqadan keyin o'zi to'xtaydi.
   - "Texnik ma'lumotni ko'rsatish" belgilansa, har bir natijada track raqami, yo'nalish va ishonch (%) ko'rinadi.
3. Natija to'g'ri bo'lsa, **"Sozlamalarni saqlash"** ni bosing. "✓ Kirish va chiqish sozlamalari saqlandi" degan xabar chiqadi.
   - O'zgarish darhol ishlaydi va dastur qayta ishga tushganda ham saqlanib qoladi.
   - **"Bekor qilish"** oxirgi saqlangan holatga qaytaradi.

### Xodim qo'shish
1. Xodim kameraga **1–2 metr** masofada, yuzi bilan to'g'ri qarab tursin. Kadrda **boshqa odam bo'lmasin**.
2. Saytdagi "Xodimlar" bo'limida ismini yozing va **"Kameradan qo'shish"** ni bosing.
3. Xodim 3 soniya qimirlamay tursin. "… qo'shildi" degan yozuv chiqadi.

Xodimni o'chirish uchun ro'yxatdagi uning ismi yonidagi **"O'chirish"** tugmasini bosing.

---

## 5. Hikvision kamera

| | |
|---|---|
| Model | DS-2CD2686G2-IZS (8 MP, motorli varifokal obyektiv) |
| Proshivka | V5.7.23 |
| IP manzil | `169.254.63.210` (statik), maska `255.255.0.0` |
| Login | `admin` (parol quyida aytilgan faylda) |
| Ulanish | Noutbukka USB-Ethernet adapter orqali, to'g'ridan-to'g'ri kabel bilan |
| Quvvat | **12V DC, kamida 2A** blok |

### RTSP manzillari
```
Kichik oqim (dastur shuni ishlatadi): rtsp://admin:PAROL@169.254.63.210:554/Streaming/Channels/102   (1280×720)
Asosiy oqim:                          rtsp://admin:PAROL@169.254.63.210:554/Streaming/Channels/101   (3840×2160)
```
> Parolda `@` belgisi bo'lsa, manzilda uni `%40` deb yozing.

Kameraning o'z veb-sahifasi brauzerda **http://169.254.63.210** manzilida ochiladi.

### Muhim: quvvat
Bu kamera ~14 W tok tortadi. **12V 1A blok yetmaydi**: kamera yonib-o'chib turadi, link esa har 10–40 soniyada uzilib qoladi. PoE orqali ulansa, faqat **802.3at (PoE+)** injektor yoki switch ishlatilsin.

### Noutbuk kamerasiga qaytish
"Kamera" bo'limidagi "Kamera manbasi" maydoniga `0` yozib saqlang.

---

## 6. Fayllar

| Fayl / papka | Vazifasi |
|---|---|
| [app.py](app.py) | Asosiy dastur: kamera o'qish, odamlarni topish va kuzatish, test rejimi, sozlamalar, veb-server |
| [counting.py](counting.py) | Kirish/chiqishni aniqlash: eshik zonasi (`DoorZoneCounter`, asosiy) va chiziq (`LineCrossCounter`), takror va qaytishdan himoya |
| [faces.py](faces.py) | Yuzni topish (YuNet), jinsni aniqlash (InsightFace), yuz izi (SFace) |
| [store.py](store.py) | SQLite baza: hodisalar, xodimlar, tashrifchilar, statistika |
| [static/index.html](static/index.html) | Sayt sahifasi (tuzilishi) |
| [static/app.css](static/app.css) | Sayt dizayni (yorug' va qorong'i rejim) |
| [static/app.js](static/app.js) | Statistika, bo'limlar, xodimlar, kamera |
| [static/door-editor.js](static/door-editor.js) | Eshik zonasini video ustida chizish va tahrirlash, test rejimi |
| [tests/test_counting.py](tests/test_counting.py) | Avtomatik testlar (47 ta) |
| [start.bat](start.bat) | Bir bosishda ishga tushirish |
| [data/visits.db](data/visits.db) | **Baza**: barcha hodisalar, xodimlar va yuz izlari |
| [data/settings.json](data/settings.json) | Sozlamalar: kamera manbasi (**parol ham shu yerda**), eshik zonasi |
| `data/settings.json.bak` | Eng birinchi (eski formatdagi) sozlamalarning zaxira nusxasi |
| `data/door_learning.json` | Eshikni avtomatik aniqlash uchun yig'ilgan kuzatuvlar (odamlar paydo bo'lgan va g'oyib bo'lgan joylar) |
| `models/yolo11s.pt` | Odamni topish modeli (asosiy) |
| `models/yolov8n.pt` | Odamni topish modeli (zaxira: `yolo11s.pt` bo'lmasa ishlatiladi) |
| `models/tracker.yaml` | BoT-SORT kuzatuvchi sozlamalari |
| `models/face_detection_yunet_2023mar.onnx` | Yuz topish modeli |
| `models/genderage.onnx` | Jins aniqlash modeli (InsightFace buffalo_l) |
| `models/face_recognition_sface_2021dec.onnx` | Yuz izi modeli |
| `models/gender_net.caffemodel`, `gender_deploy.prototxt` | Eski jins modeli, endi ishlatilmaydi, o'chirsa bo'ladi |

### Sozlamalar formati
```json
{
  "source": "rtsp://...",
  "mode": "door",
  "door": {"x1": 0.4, "y1": 0.15, "x2": 0.6, "y2": 0.85},
  "door_source": "auto",
  "line": {"x1": 0.5, "y1": 0.05, "x2": 0.5, "y2": 0.95},
  "entry_side": "A",
  "exit_side": "B",
  "confidence": 0.4
}
```
- `mode`: sanash usuli.
  - `"door"` (asosiy): kamera xona ichida, eshikka qaragan holat uchun.
  - `"line"`: eshik ostonasidagi chiziq. U faqat API orqali yoqiladi.
- `door`: qo'lda belgilangan eshik ramkasining chap-yuqori (`x1`, `y1`) va o'ng-pastki (`x2`, `y2`) burchaklari.
- `door_source`: eshik qanday aniqlanadi.
  - `"auto"`: odamlar harakatidan o'rganiladi. O'rganilgan joy `door_learning.json` dan hisoblanadi.
  - `"manual"`: `door` ishlatiladi.
- Koordinatalar **piksel emas, kadrga nisbatan 0..1** oralig'ida. Shuning uchun kamera almashsa ham zona joyida qoladi.
- `line`, `entry_side`, `exit_side`: chiziq rejimi uchun. Chiziqning `A` tomoni rasm koordinatalarida `d > 0` bo'lgan tomoni.
- Eski formatdagi fayl (`{orientation, position, invert}` yoki `mode` siz) dastur ishga tushganda **avtomatik** yangi formatga o'tkaziladi. Eski API so'rovlari ham ishlayveradi.

### Baza jadvallari
- **events**: har bir kirish yoki chiqish. Ustunlari: vaqt, yo'nalish (`in`/`out`), kuzatuv raqami, jins, `visitor_id`, `staff_id`.
- **staff**: xodimlar. Ustunlari: ism, yuz izi, qo'shilgan vaqti.
- **visitors**: kunlik tashrifchilar. Ustunlari: kun, yuz izi, jins, birinchi va oxirgi kelgan vaqti, tashriflar soni.

### Sayt API
| So'rov | Vazifasi |
|---|---|
| `GET /api/stats?date=YYYY-MM-DD` | Kunlik statistika (sana berilmasa, bugungi) |
| `GET /api/settings`, `POST /api/settings` | Sozlamalarni o'qish va saqlash (`line`, `entry_side`, `source`...) |
| `POST /api/line/test` `{"mode": "door", "door": {...}}` | Saqlanmagan eshik zonasi bilan testni boshlash yoki yangilash (chiziq uchun: `{"mode": "line", "line": {...}, "entry_side": "A"}`) |
| `GET /api/line/test?since=N` | Test holati va yangi natijalar |
| `GET /api/door/auto` | Eshikni avtomatik aniqlash holati: `learning` yoki `ready`, progress, topilgan eshik |
| `POST /api/door/auto` `{"source": "auto"}` | Avtomatik aniqlashga o'tish (`"manual"`: o'rganilgan ramkani qo'lda tahrirlash uchun olish) |
| `POST /api/door/auto/reset` | Eshikni qaytadan o'rganish |
| `POST /api/line/test/stop` | Testni to'xtatish |
| `GET /api/staff` | Xodimlar ro'yxati |
| `POST /api/staff` `{"name": "..."}` | Kameradan xodim qo'shish |
| `POST /api/staff/delete` `{"id": 1}` | Xodimni o'chirish |
| `GET /video` | Jonli video (MJPEG) |

---

## 7. Aniqlik va cheklovlar

- **100% aniqlik bo'lmaydi.** Eng yaxshi tizimlar ham jinsni 95–97% aniqlikda topadi. Quyidagilar xatoni ko'paytiradi:
  - niqob, ro'mol, qalpoq, qora ko'zoynak;
  - yomon yorug'lik, katta masofa;
  - odamning boshini burib o'tishi.
- **Chiqayotgan odamning yuzi ko'pincha ko'rinmaydi**, chunki u orqasi bilan o'tadi. Shuning uchun:
  - "Chiqdi" ustunida "Noma'lum" ko'p bo'ladi;
  - "Hozir ichkarida" soni vaqti-vaqti bilan biroz noto'g'ri turishi mumkin.
- **Ko'p odam bir-birini to'sib o'tsa**, ayrimlari sanalmay qolishi mumkin.
- **Yuzi ko'rinmagan odam** "Noyob tashrifchilar" ga alohida odam sifatida qo'shiladi, chunki u kim ekani bilinmaydi.
- **Tezlik:** shu kompyuterda (Ryzen 5 5500U, video kartasiz) sekundiga ~11–12 kadr. Eshikdan o'tayotgan odamni sanashga bu yetadi. NVIDIA video kartali kompyuterda 25+ kadr bo'ladi.

---

## 8. Maxfiylik va qonun

- **Ma'lumotlar faqat shu kompyuterda** saqlanadi va internetga yuborilmaydi.
- **Sayt faqat shu kompyuterda** ochiladi (`127.0.0.1`). Boshqa kompyuterlardan ko'rish uchun dasturni `HOST=0.0.0.0` bilan ishga tushirish kerak. Lekin unda saytni tarmoqdagi istalgan odam ochishi mumkin bo'ladi, chunki saytda parol yo'q.
- **Yuz rasmlari saqlanmaydi.** Bazaga faqat yuz izi (raqamlar) yoziladi.
- **Bemorlarning yuz izlari** har kuni yarim tunda (va dastur ishga tushganda) o'chiriladi. Statistika raqamlari esa qoladi.
- **Xodimlarning yuz izlari** saytdan o'chirmaguningizcha saqlanadi.
- Yuz izlari **biometrik shaxsiy ma'lumot** hisoblanadi. Shuning uchun:
  - eshik oldiga **"Videokuzatuv va yuzni aniqlash olib borilmoqda"** degan ogohlantirish qo'ying;
  - xodimlardan **yozma rozilik** oling;
  - qonunga muvofiqligini (O'zbekiston "Shaxsga doir ma'lumotlar to'g'risida"gi qonuni) klinika rahbariyati yoki yurist bilan kelishib oling.
- [data/settings.json](data/settings.json) faylida **kamera paroli** oddiy matn holida turadi. Bu faylni va [data/visits.db](data/visits.db) ni boshqalarga bermang.

---

## 9. Muammolar va yechimlar

| Muammo | Sababi va yechimi |
|---|---|
| Saytda "Kamera ochilmadi" | Kabel, kamera quvvati yoki parolni tekshiring. Kamera veb-sahifasi (http://169.254.63.210) ochilishi kerak. |
| Video to'xtab qoladi, link uzilib turadi | Kameraga quvvat yetmayapti. 12V **2A** blok ishlating. |
| Uzoq vaqt "Eshik o'rganilmoqda" turibdi | Eshikdan hali yetarlicha odam o'tmagan yoki eshik kadr chetida. Bir-ikki kishi eshikdan bir necha marta kirib-chiqsin. Bo'lmasa, "Qo'lda" rejimga o'tib, ramkani o'zingiz qo'ying. |
| Eshik noto'g'ri joyda aniqlandi | Ramkani sudrab to'g'rilab saqlang (qo'lda rejimga o'tadi) yoki "Qaytadan o'rganish" ni bosing. |
| Kirganlar sanalmayapti | ESHIK ramkasi eshikni to'liq qoplashi kerak: odam eshikda paydo bo'lganda uning markazi ramka ichida bo'lsin. Ramkani kattalashtirib, "Test qilish" bilan tekshiring. |
| Chiqqanlar sanalmayapti | Odam eshikdan chiqqanda u ramka ichida g'oyib bo'lishi kerak. Ramka eshikni to'liq qoplaganini tekshiring. |
| Eshik oldidan o'tganlar sanalyapti | Ramka eshikdan katta bo'lib ketgan. Uni faqat eshik o'rniga moslang. |
| Jinsi ko'pincha "Noma'lum" | Yuz ko'rinmayapti. Kamerani yuz balandligiga va eshik ro'parasiga qo'ying, yorug'likni yaxshilang. |
| Xodim qo'shishda "bir nechta yuz bor" | Kadrda faqat xodim qolsin. |
| Xodim qo'shishda "yuz yetarlicha ko'rinmadi" | Xodim kameraga yaqinroq kelib, to'g'ri qarasin. |
| Xodim tanilmayapti | Uni o'chirib, yaxshiroq yorug'likda qayta qo'shing. |
| Sayt ochilmayapti | Dastur ishlab turganini tekshiring. [start.bat](start.bat) oynasi ochiq bo'lishi kerak. |

---

## 10. Texnik talablar

- Windows 10, Python 3.12
- Python kutubxonalari: `ultralytics`, `torch`, `opencv-python`, `numpy`, `lap`. Barchasi bu kompyuterda o'rnatilgan.
- Veb-server uchun qo'shimcha kutubxona kerak emas, Python'ning standart kutubxonasi ishlatilgan.

### Modellarni yuklab olish
Modellar repoda saqlanmaydi: ular katta va har birining o'z litsenziyasi bor. Ularni yuklab, `models/` papkasiga qo'ying.

| Fayl | Qayerdan |
|---|---|
| `yolo11s.pt` | https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11s.pt (litsenziya: AGPL-3.0) |
| `genderage.onnx` | https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/genderage.onnx (InsightFace, faqat notijorat foydalanish uchun) |
| `face_detection_yunet_2023mar.onnx` | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet |
| `face_recognition_sface_2021dec.onnx` | https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface |

`models/tracker.yaml` repoda bor. `data/` papkasi (sozlamalar, baza) dastur birinchi marta ishga tushganda o'zi yaratiladi, keyin kamera manbasini saytning "Kamera" bo'limida kiriting.

> **Litsenziya haqida:** YOLO (AGPL-3.0) va InsightFace modellari (notijorat) tijorat maqsadida ishlatilsa, ularning litsenziya shartlarini alohida tekshiring.

### Testlarni ishga tushirish
```
cd C:\Users\user\Desktop\hoispital
python -m unittest discover -s tests -v
```
Testlar kamera va bazasiz ishlaydi. Ular quyidagilarni tekshiradi:
- **eshikni avtomatik aniqlash:** eshikni to'g'ri topish, oz yoki bir yoqlama ma'lumot bilan shoshilmaslik, o'tirgan odamlar va kadr chetini e'tiborga olmaslik, kamera surilganda moslashish, o'rganish paytidagi hodisalarni asl vaqti bilan qayta hisoblash;
- **eshik rejimi:** eshikdan kirish, eshikdan to'g'ri kameraga yurish, eshikdan chiqish, eshik oldidan o'tish, kamera oldidan o'tish, eshikda turib qaytish, kirib darhol chiqish, ikki odam bir vaqtda, eshikda track raqami almashishi;
- **chiziq rejimi:** kirish va chiqish to'g'ri aniqlanishi;
- chiziq ustida turish, orqaga qaytish, ikki marta kesib o'tish va chiziq atrofida aylanib yurish;
- ikki odamning bir vaqtda o'tishi;
- qiya chiziq va chiziq uchini aylanib o'tish;
- sozlamalarning saqlanishi, eski formatdan migratsiya va buzilgan sozlamalar fayli.

---

## 11. Bemorlar: QR + Telegram bot

Bu bo'lim bemorga doimiy shaxs (ism-familiya) berib, kamerada endi "Tashrifchi #5" emas, ism ko'rsatiladi.

### Qanday ishlaydi

1. Saytning **"Bemorlar"** bo'limida bitta **doimiy QR kod** bor — u hamma bemor uchun bir xil, muddati tugamaydi.
2. Bemor QR'ni Telegram orqali skanerlaydi, bot (`@BotFather`'dan yaratilgan) telefon raqami va ism-familiyasini so'raydi, so'ngra tasdiqlaydi.
3. Ro'yxatdan o'tgandan keyin, bemor reception kamerasi oldida turganida, xodim **"Bemorlar"** bo'limida uning ismini topib, **"Yuzni ro'yxatga olish"** tugmasini bosadi (xodim qo'shishdagi kabi, 3 soniya kamera orqali yuz izi olinadi).
4. Shundan keyin kamera bemorni taniganda, ekranda ismi va ishonch foizi ko'rinadi: `Ism Familiya (NN%)`.

### Ishonch darajalari

Yuzni tanish 100% aniq emas — shu sababli har doim foiz bilan ko'rsatiladi:
- **Yuqori** — `.env`'dagi `PATIENT_HIGH_CONFIDENCE` dan yuqori (standart **0.90**);
- **O'rta** — `PATIENT_MATCH_THRESHOLD` dan yuqori, lekin yuqori chegaradan past (standart **0.80**);
- Bulardan past bo'lsa — "Noma'lum" deb qoladi, bemor sifatida hisoblanmaydi (odatdagi anonim tashrifchi sifatida sanaladi, hech kim sanashdan tushmaydi).

Bu ikki chegara **hardcode qilinmagan** — haqiqiy kamera bilan bir necha kun sinab, kerak bo'lsa `.env` faylida sozlang.

### Xodim ro'yxatdan o'tish bilan bemor ro'yxatdan o'tishning farqi

Xodimlar (`staff`) va kunlik anonim tashrifchilar (`visitors`) jadvallari **o'zgarmadi** — ular avvalgidek ishlaydi. Bemorlar (`patients`) alohida, **kun bo'yicha tozalanmaydigan** doimiy jadval: bir marta ro'yxatdan o'tgan bemor ertaga ham, indinga ham o'z ismi bilan tanilади.

### Hozircha yo'q narsalar (keyingi bosqich)

Bu birinchi (MVP) bosqich — quyidagilar hali qo'shilmagan: ko'p kamera/xona bo'yicha "safar" (journey) kuzatuvi, login/rol tizimi (RBAC), analitika paneli, avtomatik ogohlantirishlar. Bular keyingi bosqichlarda qo'shiladi.

### Yangi fayllar

| Fayl | Vazifasi |
|---|---|
| [patients.py](patients.py) | Bemorlar bazasi: ro'yxatdan o'tish, yuz bo'yicha tanish, tashriflar tarixi |
| [telegram_bot.py](telegram_bot.py) | Telegram bot: QR orqali ro'yxatdan o'tish suhbati |
| [envfile.py](envfile.py) | `.env` faylini o'qish (qo'shimcha kutubxonasiz) |
| [static/patients.js](static/patients.js) | "Bemorlar" bo'limi: QR, ro'yxat, qidirish, profil |
| [tests/test_patients.py](tests/test_patients.py) | Bemor identifikatsiyasi testlari |
| `.env` | Telegram tokeni va ishonch chegaralari (maxfiy, git'ga qo'shilmaydi) |

### Maxfiylik qo'shimchasi

[8-bo'limdagi](#8-maxfiylik-va-qonun) talablar endi bemor ismi/telefoniga ham tegishli: bu ham **shaxsga doir ma'lumot**. Telefon raqami hech qachon saytning API orqali to'liq ko'rinmaydi (doim `+998 90 *** ** 33` kabi maxfiylashtirilgan), uni faqat Telegram bot jarayonining o'zi biladi. Bot tokeni hech qachon loglanmaydi, saytga chiqarilmaydi.

---

## 12. Telegram bot VPS'da (registry rejimi)

Kamera noutbukka kabel bilan ulangan, shuning uchun kamera va yuz tanish **noutbukda** qoladi. Telegram bot esa noutbuk o'chiq bo'lsa ham ishlashi uchun **VPS'da** turadi.

```
Bemor ─► Telegram ─► VPS: registry_server.py (bot + bemorlar ro'yxati + QR tokenlar)
                              ▲  HTTPS + REGISTRY_SECRET
                              │
                     Noutbuk: app.py + registry_client.py (kamera, yuz izlari, statistika)
```

- Noutbuk har 10 soniyada VPS'dan yangi bemorlarni oladi. Bemor id'lari ikkala joyda bir xil.
- Klinika kamerasidan olingan yuz izlari faqat noutbukda qoladi. Web app'dagi **selfi izi** VPS'da hisoblanadi va saqlanadi, keyin noutbukka sinxron qilinadi (13-bo'lim).
- Kamera QR'ni o'qisa, token VPS'da tekshiriladi. Bemorga xabar VPS'dagi bot orqali boradi.
- Bemorni saytdan o'chirish uni VPS'dan ham o'chiradi.
- Internet uzilsa, kamera va sanash ishlayveradi. Faqat yangi ro'yxatdan o'tganlar va QR check-in kutib turadi.

**VPS:** `/opt/clinic-bot`, servis `clinic-bot` (`systemctl status clinic-bot`, loglar: `journalctl -u clinic-bot -f`). `.env` da `TELEGRAM_BOT_TOKEN` va `REGISTRY_SECRET` bor. nginx HTTPS orqali `127.0.0.1:8090` ga uzatadi.

**Noutbuk `.env`:** `REGISTRY_URL` va `REGISTRY_SECRET` (VPS'dagi bilan bir xil). Bu yerda `TELEGRAM_BOT_TOKEN` **bo'lmasligi kerak**: bitta tokenni ikki joyda ishlatib bo'lmaydi.

Kodni yangilash: o'zgargan fayllarni (`envfile.py store.py patients.py checkin.py telegram_bot.py registry_server.py`) `/opt/clinic-bot/` ga ko'chirib, `systemctl restart clinic-bot`.

---

## 13. Web app: ro'yxatdan o'tish va yuzni qo'shish

Bemor klinikaga kelmasdan, telefonidan ro'yxatdan o'tadi. Bot: **@Klinikamehmonibot**, web app: `https://ip-93-115-20-254-159908.vps.hosted-by-mvps.net/app/` (faqat Telegram ichida ishlaydi).

1. Bemor botda `/start` bosadi yoki pastdagi **"Ro'yxatdan o'tish"** menyu tugmasini bosadi. Telegram ichida web app ochiladi.
2. **Rozilik.** Qanday ma'lumot olinishi va nima uchunligi ko'rsatiladi. Belgi qo'yilmasa davom etib bo'lmaydi.
3. **Telefon.** "Raqamni ulashish" tugmasi bosilganda Telegram raqamni botga yuboradi. Bot raqam aynan shu foydalanuvchiniki ekanini tekshiradi (`contact.user_id`), shuning uchun boshqaning raqamini yuborib bo'lmaydi.
4. **Ism-familiya.**
5. **Yuz (Face ID uslubi).** Doira ichida old kamera, atrofida chiziqchali halqa. Hech qanday tugma bosilmaydi:
   - avval bemor yuzini doiraga joylaydi; yuz markazda, yaqin va to'g'ri qaragan bo'lsa, 3 ta kadr o'zi olinadi;
   - keyin **o'ngga → chapga → tepaga → pastga** buriladi. Har bir tomonda bosh yetarlicha burilganda (~20°) kadr o'zi olinadi, halqaning o'sha qismi yashil bo'ladi;
   - telefon har ~0.25 soniyada kichik kadrni `/webapp/pose` ga yuboradi. VPS YuNet'ning 5 nuqtasi bo'yicha bosh holatini hisoblaydi (~40 ms).
6. VPS yakunda har bir kadrni **qayta tekshiradi**: yuz bitta, hamma kadrda o'sha odam, bosh haqiqatan aytilgan tomonga burilgan. Yuz izi to'g'ri qaragan kadrlardan olinadi, burilgan kadrlar kichik vazn bilan qo'shiladi (eshik ustidagi kamera yuzni burchak ostida ko'radi). Model klinika kamerasidagi bilan **aynan bir xil** (YuNet + SFace). **Rasmlar saqlanmaydi**, faqat 128 ta sondan iborat iz saqlanadi.
7. Noutbuk 10 soniya ichida izni oladi. Kamera bemorni taniganda, u klinika kamerasida yozilgan iz (bo'lsa) va selfi izidan qaysi biriga yaqinroq bo'lsa, shu bilan solishtiradi.

**Xavfsizlik:** web app'ning har bir so'rovi Telegram `initData` imzosi bilan tekshiriladi (bot tokeni bilan HMAC, 24 soatdan eski bo'lsa rad etiladi). Bitta foydalanuvchi yuzni 5 soniyada bir martadan ko'p yubora olmaydi.

**Cheklovlar:**
- Telefon selfisi va eshik kamerasidagi tasvir bir-biridan farq qiladi: masofa, burchak, yorug'lik boshqacha. Shuning uchun tanish ishonchi past chiqishi mumkin. Haqiqiy kamerada bir necha kun sinab ko'ring. Kerak bo'lsa, bemorni reception'da **"Yuzni ro'yxatga olish"** tugmasi yoki QR check-in bilan klinika kamerasidan ham qo'shing: ikkala iz birga ishlatiladi.
- Bosh burilishlari oddiy jonlilik tekshiruvi vazifasini bajaradi: qotib turgan bitta rasm bilan o'tib bo'lmaydi. Lekin oldindan yozib olingan video bilan, nazariy jihatdan, aldash mumkin.
- Telegram Desktop (Windows) eski Edge WebView ishlatadi, u yerda jonli kamera ishlamaydi. Yuzni telefondan qo'shish kerak.

**Muhim:** selfi izi biometrik ma'lumot hisoblanadi va **VPS'da saqlanadi**. 8-bo'limdagi talablar (rozilik, qonun) bunga ham tegishli. Rozilik matni web app'ning birinchi qadamida ko'rsatiladi.

Yangi fayllar: [webapp/index.html](webapp/index.html) (web app), [face_enroll.py](face_enroll.py) (selfidan yuz izi), [webapp_auth.py](webapp_auth.py) (Telegram imzosini tekshirish), [tests/test_webapp.py](tests/test_webapp.py).

VPS'ga yangilash: `face_enroll.py webapp_auth.py` va `webapp/` papkasini ham ko'chiring, `models/` ga `face_detection_yunet_2023mar.onnx` va `face_recognition_sface_2021dec.onnx` ni qo'ying. VPS `.env` da `WEBAPP_URL=https://.../app/` bo'lsin.

---

## 14. Reception'da avtomatik bog'lash: web app selfisi → klinika kamerasi

**Muammo.** Telefon selfisi va klinika kamerasidagi tasvir bir-biridan juda farq qiladi: masofa, burchak, obyektiv va yorug'lik boshqa. O'lchovlarda bir odamning selfisi bilan kameradagi tasviri o'xshashligi 30–76% chiqdi. 80% chegarada faqat selfi bilan tanish ishonchsiz.

**Yechim.** Bemor reception'da web app orqali yuzini ro'yxatdan o'tkazayotganda kamera ham uni ko'rib turadi. Shu vaqt ichida kamera ko'rgan odamlardan selfiga eng o'xshashi topiladi va **kameraning o'z izi** bemorga yoziladi. Keyingi safar kamera bemorni o'z tasviri bilan solishtiradi, shuning uchun o'xshashlik ancha yuqori chiqadi.

1. VPS yuz qadamining boshlanish va tugash vaqtini (epoch) `camera_link_sessions` jadvaliga yozadi.
2. Noutbuk oxirgi 5 daqiqada kadrda ko'ringan treklarning yuz izini va vaqtini xotirada saqlaydi (`camera_link.FaceArchive`). Har 3 soniyada kutilayotgan sessiyalarni so'raydi (`/camera-link/pending`).
3. Sessiya vaqtida (boshlanishdan 15 s oldin → tugashdan 90 s keyin) ko'ringan odamlardan selfiga eng o'xshashi tanlanadi. Bog'lash uchun quyidagi shartlarning hammasi bajarilishi kerak:
   - o'xshashlik `CAMERA_LINK_MIN` (0.40) dan yuqori;
   - ikkinchi nomzoddan kamida `CAMERA_LINK_MARGIN` (0.10) oldinda;
   - nomzod xodim emas va boshqa bemorga tegishli emas.
4. Shartlar bajarilsa, kamera izi bemorga yoziladi (faqat noutbukda, VPS'ga chiqmaydi). Bot "Klinika kamerasi ham sizni tanidi" deb xabar beradi, web app'da "Klinika kamerasi: Bog'landi ✓" ko'rinadi.
5. Topilmasa (boshqa odamlar bilan aralashsa, yuz ko'rinmasa yoki bemor kadrda bo'lmasa), bemorga **«📱 QR kodim»** orqali bog'lanish taklif qilinadi.

Konsolda har bir natija yoziladi: `Kamera bog'lash: Ism -> linked (o'xshashlik 0.55, ikkinchi nomzod 0.10, nomzodlar 2)`. Chegaralarni shu raqamlarga qarab `.env` da sozlang.

**Shart:** reception kamera ko'rish maydonida bo'lishi kerak. Bemor telefonga qarab turganda ham yuzi kameraga qisman ko'rinsin.

**Kamera oqimi.** Dastur kameraning asosiy oqimini (`Channels/101`, 2688×1520, 12 kadr/s) oladi. Odamni topish kichraytirilgan kadrda bajariladi, yuz esa asl kadrdan kesib olinadi: 720p oqimga nisbatan yuz 2 barobardan ko'proq katta bo'ladi. Kameraning eski sozlamasi `data/camera-channel101.backup.xml` faylida saqlangan.
