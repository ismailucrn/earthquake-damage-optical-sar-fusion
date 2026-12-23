# CLAUDE.md

Bu dosya, bu repoda çalışan Claude oturumları (ve insanlar) için kalıcı talimatlardır.
Kullanıcıyla **Türkçe** konuşulur. Kod, değişken adları, commit mesajları ve docstring'ler İngilizce.

## 1. Proje özeti

- **Ders:** YZM5110 Multimodal Learning, Practical Project. Notun %30'u, bireysel.
- **Teslim:** 23 Aralık 2026. Rapor `<Soyad>_YZM5110_Practical.pdf` (1. sayfada repo URL'i),
  public repo + sabitlenmiş commit/tag, demo + yedek demo kaydı.
- **Konu:** Deprem sonrası bina hasarı tespiti. Girdi: **afet öncesi optik** (Maxar, RGB) +
  **afet sonrası SAR** (Capella/Umbra, tek bant). Veri: **BRIGHT**, yalnız **Türkiye 2023** alt kümesi.
- **Tek cümle:** İki görüntü kaymış, gürültülü ya da eksik olduğunda hangisine güveneceğini
  ayarlayan (güvenilirlik kapısı) ve emin olmadığı binaları "saha ekibi baksın" diye ayıran
  (kalibre çekimser kalma) bir hasar segmentasyon modeli.
- **Kullanıcı senaryosu:** Depremden sonraki ilk 24–72 saatte ekip yönlendiren arama kurtarma
  koordinatörü. Bina ayak izleri (OSM/kadastro) önceden bilinir; görev *ayak izi içinde hasar
  sınıflandırması*dır (BRIGHT makalesi Tablo 7 ile aynı kurulum).
- **Ayrıntılı plan (tek doğruluk kaynağı):** "Deprem hasarı projesi: yol haritası" Claude Doc'u
  (https://claude.ai/artifact/RzJ5mLFaNxkys3f2BSePsx). Plan değişirse önce orası, sonra bu dosya güncellenir.

### Modalitelerin rolü (raporda dürüstçe yazılacak)
- **Optik (öncesi):** Bina nerede, nasıl görünüyordu. Hasarı **göstermez**.
- **SAR (sonrası):** Hasarın tek kanıtı. Tek kanal, speckle'lı; tek başına binayı ayırmak zor.
- Bina ayak izleri verildiği için optik katkının bir kısmı zaten karşılanıyor. Yalnız-SAR ve
  yalnız-optik deneyleri bunu doğrudan ölçer. Optik anlamlı katkı yapmazsa **raporda açıkça yazılır**.
- "Yalnız optik" modeli ancak bina tipine dayalı bir önsel öğrenebilir; asıl unimodal rakip **yalnız SAR**.

## 2. Veri

| Dosya (HF `Kullervo/BRIGHT` = Zenodo 14619797) | Boyut | İçerik |
|---|---|---|
| `pre-event.zip` | ~9.9 GB | Afet öncesi optik, RGB GeoTIFF |
| `post-event.zip` | ~3.3 GB | Afet sonrası SAR, tek bant |
| `target.zip` | ~48 MB | Etiket: 0 arka plan, 1 sağlam, 2 hasarlı, 3 yıkılmış |

- Türkiye (veriyle doğrulandı, `results/baseline_s0/data_report.json`): **1.114 karo** (BRIGHT toplamı 4.246),
  açılmış ~5.9 GB (optik 3.5, SAR 1.2, etiket 1.2), 0.3–0.35 m, 1024×1024.
  Binalar (sağlam / hasarlı / yıkılmış): train 45.570 / 1.757 / 1.299 · val 6.988 / 256 / 207 ·
  test 13.563 / 405 / 261. Hasarlı + yıkılmış ≈ %6: güçlü sınıf dengesizliği.
- Dosya adı biçimi: `<olay>_<no>_pre_disaster.tif`, `_post_disaster.tif`, `_building_damage.tif`.
  Türkiye öneki **`turkey-earthquake_`** (BRIGHT bölünme listelerinden doğrulandı, ör. `turkey-earthquake_00000001`).
- **İndirme:** `remotezip` ile HTTP range isteği, yalnız Türkiye dosyaları, varsayılan kaynak **HF `Kullervo/BRIGHT`**
  (`--source hf`). Zenodo hem Kaggle'a hem Mac'e 403 ("unusual traffic") döndü; `--source zenodo` yedek olarak kaldı.
  Range olmazsa `--full` ile tam zip indirilip Türkiye dışı silinir.
- **Bölünme:** BRIGHT reposunun `standard_ML` train/val/test listeleri Türkiye'ye filtrelendi:
  **777 / 113 / 224 karo** (`data/splits/`, `scripts/make_splits.py`, BRIGHT commit `5926914`).
  Zaman kalırsa şehir bazlı bölme ek kontrol olarak koşulur.
- **Hazırlık:** SAR **uint8** (0–255) geliyor, bu yüzden log dönüşümü yok; normalizasyon **eğitim setinden**
  (karo başına değil): ortalama 46.4, std 39.1, p1 0, p99 164 (`sar_stats.json`).
  Optik için ImageNet normalizasyonu. Ayak izi maskesi = etiket > 0 ve modele **ayrı bir girdi kanalı** olarak verilir. Bina düzeyi
  değerlendirme için her hasar sınıfının bağlantılı bileşenleri (değen ama farklı etiketli binalar ayrı kalır).
  Eğitimde 512×512 rastgele kırpım + çevirme/döndürme; değerlendirmede tam 1024×1024 karo (UNet tam evrişimli,
  kayan pencere gerekmiyor).
- **Görev (`task`):** `footprint` (varsayılan): yalnız ayak izi pikselleri üzerinde 3 sınıf (sağlam, hasarlı,
  yıkılmış), arka plan yok sayılır. `full`: BRIGHT'ın 4 sınıflı kurulumu (karşılaştırma için).
- **Önbellek:** `scripts/prepare_cache.py` her karo için bir `.npz` (`pre`, `post`, `label`), yalnız train'den
  `sar_stats.json` ve sayıları doğrulamak için `data_report.json` yazar.
- **Lisans:** Optik ve etiketler CC-BY-NC-4.0, SAR CC-BY-4.0. Repoya **veri konmaz**; yalnız
  indirme betikleri, bölünme listeleri ve demo için en fazla 2–3 örnek karo (lisans atfıyla).

### Ortam kısıtları
- **Bulut Claude ortamı Zenodo ve Hugging Face'e erişemez.** Veri indirme Ismail'in Mac'inde ya da
  Kaggle/Colab'da yapılır. Bulut oturumu kodu yazar ve CPU'da sentetik veriyle test eder.
- **Kaggle (ana eğitim yeri):** 2×T4 / P100, haftada 30 saat. Önbelleğe alınmış karolar bir kez Kaggle
  veri seti olarak yüklenir. **Colab:** yedek, checkpoint'ler Drive'a. **Mac (16 GB, MPS):** indirme,
  hazırlık, küçük örnek, demo, gecikme ölçümü.
- Mac'te repo: `/Users/ismail/Desktop/master/multimodal/yzm5110-practical`, `.venv` (Python 3.11, uv).
  Çalıştırma `.venv/bin/python ...`. `gh` Mac'te `/opt/homebrew/bin/gh`, `pdftotext` kurulu değil.

## 3. Mimari

1. **Baseline (I9) — erken füzyon:** optik (3) + SAR (1) → 4 kanallı girdi, ImageNet ön eğitimli
   ResNet-34 encoder'lı UNet (`segmentation_models_pytorch`). Kayıp: cross-entropy + Lovász (BRIGHT ile aynı).
   ~5.000 iterasyon, batch 8, 512 kırpım (BRIGHT 50.000 kullanıyor).
2. **İki kollu model:** Modalite başına ayrı ResNet-34 encoder. Her ölçekte
   `F = w_opt * F_opt + w_sar * F_sar`, ortak decoder. Kapısız sürümde ağırlıklar sabit 0.5.
3. **Güvenilirlik kapısı (ana katkı):** Ucuz kalite sinyalleri + iki encoder'ın en derin özelliklerinin
   ortalaması → küçük MLP → softmax → `(w_opt, w_sar)`. Uçtan uca eğitilir. Sinyaller:
   - *Hizalama skoru:* optik ve SAR kenar haritaları arasındaki normalize çapraz korelasyonun tepe değeri ve kayması.
   - *Speckle düzeyi:* homojen pencerelerde ENL tahmini (ortalama² / varyans).
   - *Eksik bayrağı:* karo boş ya da sabitse 1.
4. **Bozulma augmentasyonu (eğitimde):** SAR'ı 0–16 px kaydırma, gamma speckle, modalite dropout,
   optik karoyu başka bir karoyla değiştirme (çelişki). **Aynı augmentasyon kapısız modele de uygulanır**
   ki kazancın kapıdan mı augmentasyondan mı geldiği ayrılabilsin.
5. **Çekimser kalma:** Validation'da sıcaklık ölçekleme. Bina başına ayak izi içindeki piksel
   olasılıkları ortalanır; en yüksek olasılık eşiğin altındaysa bina "sahaya bak" olur. Eşik taranarak
   risk–kapsama eğrisi çıkar.

## 4. Değerlendirme (PDF bölüm 4 isterleri)

| İster | Deney | Modeller | Çıktı |
|---|---|---|---|
| I9 basit referans | Temiz test | Erken füzyon UNet | mIoU, sınıf F1 |
| I10 unimodal | Aynı kurulum, tek girdi | Yalnız SAR, yalnız optik | mIoU tablosu |
| I11 ablasyon | Kapı ve augmentasyonun payı | İki kollu sabit 0.5; kapı−aug; aug−kapı; tam model | mIoU temiz + bozuk |
| I12 eksik/gürültülü/çelişkili | Bozulma grid'i, yalnız test zamanında | Tüm modeller | Şiddete göre mIoU |
| I13 kalite–maliyet | Karo başına çıkarım | Tüm modeller | Parametre, ms/karo (T4, MPS), bellek, kapı ek yükü |
| I14 hata analizi | Yanlış ve çekimser binalar | Tam model | Kategori sayıları, örnek görseller |

**Bozulma grid'i:** SAR kayması 0/2/4/8/16 px (rastgele yön) · speckle L = 8/4/2/1 · optik eksik ·
optik yanlış karo · SAR eksik (beklenen davranış: çekimser kalmak) · optik bulut yamaları %10–50.

**Başarı ölçütleri (öneri, baseline çıktıktan sonra sabitlenip raporda öyle yazılır):**
S1 temiz mIoU'da kapılı model basit füzyonun 1 puan altına düşmez · S2 bozuk grid ortalamasında
3 seed'de tutarlı üstünlük · S3 yıkılmış sınıfı AURC, %80 kapsamada rastgele çekimserden belirgin iyi ·
S4 bozuk koşulda ECE daha düşük · S5 kapı ek yükü toplam sürenin %10'undan az.

**Seed'ler:** Erken füzyon, kapısız-augmentasyonlu iki kollu ve tam model 3 seed; diğerleri 1 seed.

## 5. Dizin yapısı (hedef)

```
CLAUDE.md                 bu dosya
README.md                 kurulum, çalıştırma, sonuç özeti (teslimde güncellenir)
configs/                  deney YAML'ları (baseline.yaml, sar_only.yaml, two_branch.yaml, gated.yaml, ...)
data/                     veri (git'e girmez; bkz. data/README.md)
  splits/                 Türkiye'ye filtrelenmiş train/val/test listeleri (git'e GİRER)
docs/                     notlar, literatür, rapor kaynakları, diyagramlar
  report/                 rapor taslağı ve figürler
notebooks/kaggle/         Kaggle'da koşulan ince defterler (mantık src/'de kalır)
results/<run_id>/         metrics.json, config.yaml, log; checkpoint'ler git'e girmez
scripts/
  download_bright_turkey.py   remotezip ile seçici indirme
  prepare_cache.py            GeoTIFF → .npy/PNG önbellek + SAR istatistikleri
  train.py                    config ile eğitim
  evaluate.py                 temiz + bozulma grid'i değerlendirmesi
  benchmark.py                gecikme / bellek (I13)
  make_tables.py              results/ → rapor tabloları ve figürler
src/gated_fusion/
  data/                   dataset, bölünmeler, normalizasyon
  corruptions.py          kayma, speckle, eksik, yanlış karo, bulut (augmentasyon + test grid'i)
  quality_signals.py      hizalama, ENL, eksik bayrağı
  models/                 early_fusion.py, two_branch.py, gate.py
  losses.py               CE + Lovász
  calibration.py          sıcaklık ölçekleme, ECE
  selective.py            bina düzeyi çekimser kalma, risk–kapsama, AURC
  metrics.py              mIoU, sınıf F1, bina düzeyi metrikler
app/                      Gradio demo (karo seç, bozulma sürgüsü, hasar haritası + çekimser binalar)
tests/                    pytest, CPU'da sentetik tensörlerle; veri gerektirmez
```

Eski fikre (Resmî Gazete / belge arama) ait `docs/idea_research.md`, `docs/literature_scan_2026-12-15.md`
ve `docs/degradis_repo_check.md` tarihçe olarak kalır; yeni işte referans alınmaz.

## 6. Kurallar

### Git (zorunlu)
- **Her geliştirmeden, her önemli değişiklikten ve her milestone'dan sonra commit at ve GitHub'a push et.**
  Bir oturumu commit'lenmemiş/push'lanmamış iş bırakarak bitirme.
- Commit'ler küçük ve tek amaçlı; mesaj İngilizce, emir kipinde (ör. `Add SAR shift corruption`).
- **Commit'ler Ismail adına atılır, Claude adına değil.** Author ve committer:
  `Ismail Ucuran <89876113+ismailucrn@users.noreply.github.com>`
  (`git config user.name "Ismail Ucuran"` ve `git config user.email "89876113+ismailucrn@users.noreply.github.com"`).
  Commit mesajlarına `Co-Authored-By: Claude`, `Claude-Session` gibi Claude satırları **eklenmez**.
- Milestone'larda (baseline sonucu, tam model sonucu, teslim) annotated tag: `m1-baseline`, `m2-gated`, `v1.0-submission`. 23 Aralık: rapor biçimi resmîleştirildi, teslim sürümü `v1.1-submission`; aynı gün repo `earthquake-damage-optical-sar-fusion` adını aldı, son teslim etiketi `v1.2-submission` (rapor bu etikete atıf yapar). Mac klasörünün adı değişmedi.
- Veri, checkpoint (`*.pt`, `*.ckpt`), büyük `.npy` ve gizli anahtarlar commit'lenmez. `.gitignore`'a bak.
- Ismail 17 Aralık'ta `main`'e doğrudan commit/push izni verdi. Bulut oturumları değişiklikleri kendi `claude/...` dalında
  test edip `main`'e fast-forward ile taşır; ayrı PR açmak gerekmiyor. Geçmiş yeniden yazılmaz, force-push yapılmaz.

### Kod
- Python 3.11, PyTorch. Mantık `src/gated_fusion/` içinde; betikler ve defterler incedir, yalnız config okuyup çağırır.
- Her deney bir YAML config ile tanımlanır; sihirli sayı koda gömülmez. Config, seed ve git commit hash'i
  `results/<run_id>/` içine kaydedilir.
- Cihaz seçimi `cuda → mps → cpu`; Mac'te MPS, Kaggle'da CUDA çalışmalı. AMP opsiyonel.
- Her 500 iterasyonda checkpoint (Kaggle/Colab kesintilerine karşı); kaldığı yerden devam edebilmeli.
- Bozulmalar seed ile **deterministik** olmalı; test grid'i her model için aynı bozulmuş girdiyi görür.

### Bilimsel dürüstlük
- Test seti yalnız son değerlendirmede kullanılır. Sıcaklık, çekimser eşiği ve hiperparametreler **validation** ile seçilir.
- SAR normalizasyon istatistikleri yalnız eğitim setinden.
- Olumsuz sonuçlar (kapı augmentasyonlu kapısız modeli geçemezse, optik katkı yapmazsa) saklanmaz, raporlanır.
- Seed sayısı, iterasyon kısaltması, komşu karo sızıntısı gibi sınırlar raporda yazılır.
- Rapordaki her sayı `results/` altındaki bir JSON'dan `make_tables.py` ile üretilir; elle yazılmaz.
- Ödev metni AI beyanı istemiyor; Ismail 22 Aralık'ta rapordaki AI paragrafının kaldırılmasını istedi. Ders kuralı (1. hafta slaytı): AI fikir üretimi için kullanılmamalı, kararlar öğrenciye ait olmalı, sorulursa kullanım gizlenmez.

### Testler
- `pytest -q` CPU'da birkaç saniyede, veri olmadan geçmeli. Her yeni modül kendi testiyle gelir. Asgari kapsam:
  - bozulmalar: şekil/dtype korunur, şiddet 0 = kimlik, seed ile tekrarlanabilir;
  - kalite sinyalleri: kaydırılmış girdide hizalama skoru düşer, ek speckle ENL'yi düşürür, sıfır karoda eksik bayrağı 1;
  - modeller: rastgele 2×4×256×256 girdide doğru çıktı şekli; kapı ağırlıkları toplamı 1;
  - metrikler/kalibrasyon/çekimser: elle hesaplanmış küçük örneklerle karşılaştırma.
- Push'tan önce testler çalıştırılır; kırık testle push edilmez.

## 7. Takvim ve karar noktası

| Gün | İş | Gün sonu çıktısı |
|---|---|---|
| 18 Ara | Literatür taraması (2 sa), Türkiye verisi, önbellek, dataloader, baseline ilk koşu | **Devam/vazgeç:** baseline mIoU. Yoksa B planı: kuş tanıma |
| 19 Ara | İki kollu model, yalnız SAR/optik, bozulma modülü, bina düzeyi değerlendirme | Unimodal tablo, test edilmiş bozulmalar |
| 20 Ara | Kalite sinyalleri + kapı, augmentasyonlu eğitim, kalibrasyon, çekimser kalma | Tam modelin ilk sonucu |
| 21 Ara | Kalan seed'ler/ablasyonlar, bozulma grid'i, gecikme/bellek, tablo betikleri | Tüm sayılar |
| 22 Ara | Hata analizi, Gradio demo + kayıt, rapor 1–5 | Demo, rapor yarısı |
| 23 Ara | Rapor 6–7, diyagramlar, README, repo public + tag, PDF | Teslim |

**Zaman yetmezse kesme sırası:** bulut bozulması ve şehir bazlı bölme → augmentasyonsuz kapılı model → seed 3'ten 2'ye.
**Kesilmez:** yalnız SAR karşılaştırması, kapısız-augmentasyonlu ablasyon, eksik SAR testi, demo kaydı.

## 8. Opsiyonel orijinal katkılar (çekirdek bittikten sonra)

Kullanıcı ekstra özellik eklemeye izin verdi; ancak çekirdek takvimi tehlikeye atmadan:
- **Çekimser kalmanın gerekçesi:** her "sahaya bak" binası için kapı ağırlıklarından ve sinyallerden bir neden
  etiketi ("SAR eksik", "kayma şüphesi", "yüksek speckle", "model kararsız"). Koordinatöre ne kontrol edeceğini söyler.
- **Mahalle/blok düzeyi öncelik haritası:** yıkılmış olasılığı × bina alanı ile blok skoru; ekip yönlendirme için sıralı liste.
- **Kapı ağırlığı haritası** figürü: hangi bölgede model SAR'a, hangisinde optiğe güvendi.
- **Şehir dışı genelleme:** bir şehirde eğit, diğerinde test (veri izin verirse).
