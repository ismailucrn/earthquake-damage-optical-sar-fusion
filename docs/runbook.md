# Çalıştırma rehberi

## 1. gün: veri + basit model (baseline)

### A) Kaggle'da her şey (önerilen)
1. Kaggle'da yeni bir notebook aç, `notebooks/kaggle/day1_data_and_baseline.ipynb` dosyasını içe aktar
   (File → Import Notebook → GitHub ya da dosya yükle).
2. Sağ panel: **Accelerator = GPU T4 x2**, **Internet = On**.
3. *Run All*. Sırasıyla: repo klonlanır, Türkiye karoları Zenodo'dan indirilir (~3 GB), önbellek kurulur,
   baseline 5.000 iterasyon eğitilir (~25–40 dk), val sonucu yazdırılır.
4. *Save Version* (Save & Run All) ile çıktıyı kaydet. Sonraki defterlerde bu çıktıyı *Add Data → Notebook output*
   ile ekleyip `CACHE_INPUT` değişkenine yolunu yaz; indirme tekrarlanmaz.
5. `results_small.zip` dosyasını indir, Mac'te repoda `results/` altına aç ve commit'le
   (ya da sohbete yükle, ben commit'lerim).

### B) Mac'te veri hazırlığı (yedek)
```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_bright_turkey.py --out data/raw --list-only   # boyutları gör
.venv/bin/python scripts/download_bright_turkey.py --out data/raw               # yalnız Türkiye
.venv/bin/python scripts/prepare_cache.py --raw data/raw --cache data/cache
.venv/bin/python scripts/train.py --config configs/smoke.yaml                   # 1-2 dk, boru hattı kontrolü
```
`data/cache/` klasörü Kaggle'a veri seti olarak yüklenebilir.

### Range isteği çalışmazsa
`--full` bayrağı zip'leri tamamen indirir (11.3 GB), yalnız Türkiye dosyalarını çıkarır ve zip'i siler.

## Komutlar
| Ne | Komut |
|---|---|
| Testler (CPU, veri gerekmez) | `pytest -q` |
| Eğitim | `python scripts/train.py --config configs/baseline.yaml --set seed=1` |
| Val değerlendirme | `python scripts/evaluate.py --run results/baseline_s0 --split val` |
| Test (yalnız son sonuçlar) | `python scripts/evaluate.py --run results/baseline_s0 --split test` |
| Unimodal | `configs/sar_only.yaml`, `configs/optical_only.yaml` |

Aynı komut tekrar çalıştırılırsa eğitim `last.pt`'den devam eder (Kaggle oturumu kesilirse).
Ön eğitimli ResNet-34 ağırlıkları ilk çalıştırmada indirilir (internet gerekir).

## Son turdan sonra (post-final)

1. `notebooks/kaggle/post_final.ipynb` (metadata: `kernel-metadata.post_final.template.json`, girdi: day-1 + final-runs çıktısı).
   Hata analizi (test, gated ve erken füzyon seed 0), `make_figures.py --final` (val + test), demo varlıkları.
2. Çıktılar: `post_final_small.zip` (json + png → `results/` ve `docs/report/figures/`), `demo_assets.zip`
   (gated checkpoint + kalibrasyon + 3 test karosu; **checkpoint ve karolar git'e girmez**).
3. Demo (Mac): `pip install -r requirements-demo.txt` sonra
   `.venv/bin/python app/demo.py --run demo/final_gated_het_s0 --tiles demo/examples --cache-dir demo --device mps`
