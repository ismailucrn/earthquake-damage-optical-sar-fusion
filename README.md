# yzm5110-practical

> **Durum: placeholder.** Proje fikri henüz kesinleşmedi; yapı ve isimler değişebilir.

YZM5110 dersi Practical dönem projesi. Çalışma başlığı: **güvenilirlik kapılı çok modlu belge arama**.
Görsel arama (ColPali) ile metin aramayı (BM25, PDF metin katmanı veya OCR), sayfanın durumuna bakan
hafif bir kapı ile sorgu başına ağırlıklandırmak.

Fikir araştırması ve plan: [`docs/idea_research.md`](docs/idea_research.md)

## Yapı

```
configs/              deney ayarları
data/                 veri (git'e eklenmez, bkz. data/README.md)
docs/                 rapor, notlar, diyagramlar
results/              deney çıktıları (büyük dosyalar git'e eklenmez)
scripts/              çalıştırma betikleri
src/gated_fusion/     kaynak kod
tests/                testler
```

## Kurulum

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Teslim

23 Aralık 2026.
