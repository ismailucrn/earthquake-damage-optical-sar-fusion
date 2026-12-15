# Degradis reposu incelemesi (15 Aralık 2026)

Repo: github.com/utkarsh-lal/degradis. İncelenen commit: `6eca4bb` (13 Aralık 2026). Kod MIT lisanslı. Veri lisansları alt kümeye göre değişiyor; ayrıntı `LICENSING.md` dosyasında.

## Kısa cevap

**Evet, skorlar sorgu düzeyinde paylaşılmış, hatta sorgu × sayfa matrisi olarak.** Her (model, alt küme, bozulma koşulu) hücresi için:
- tam bir fp16 skor matrisi var (`<koşul>.npz`, anahtar `scores`, boyut `n_queries × n_docs`),
- yanında `qids` ve sayfa kimliklerini içeren bir JSON dosyası var.

Matrisler git'te değil, Zenodo'da (DOI 10.5281/zenodo.24406003): ViDoRe V1 için 1.9 GB, finans ve look-alike sayfalar için 15 GB. Repoda örnek olarak yalnızca colSmol/shiftproject matrisleri var; formatı onlardan doğruladım (`clean.npz`: 100 × 1000, float16).

**Bu, şu anlama geliyor:** Aşağıdakilerin hepsi **GPU'suz**, yalnızca bu matrislerle hesaplanabilir:
- oracle etiketleri,
- RRF ve min–max füzyon baseline'ları,
- skora dayalı kapı sinyalleri (skor netliği, iki listenin örtüşmesi),
- kapının kendisi.

## Kapsam: ColPali ile OCR'ın aynı hücrede bulunduğu yerler

Kaynak: `results/merged_v2/results.jsonl` (5.952 satır) ve `results/v1_1/results.jsonl`.

| Sistem | Alt kümeler | Koşul sayısı |
|---|---|---|
| `vidore/colpali-v1.3` | ViDoRe V1'in 10 alt kümesi + V3 finance + FinSlides + look-alike | 49 (temiz + 12 tip × 4 şiddet) |
| `ocr/bm25-tesseract` (zayıf OCR) | shiftproject, synthDocQA-AI, synthDocQA-energy, tabfquad, tatdqa | 49 |
| `ocr/bm25-surya` (güçlü OCR) | arxivqa, docvqa, synthDocQA-AI, -gov, -health, tabfquad, tatdqa | 25 (temiz + şiddet 2 ve 4) |
| `ocr/bm25-surya`, `ocr/bm25-tesseract`, `ocr/bge-m3-surya` | V3 finance, FinSlides, look-alike | 7 (temiz, defocus 1–4, ink bleed 4, motion blur 4) |

Ek olarak 10 görsel retriever daha var: ColQwen2/2.5, ColQwen3-4B, Tomoro-ColQwen3-8B, jina-v4, DSE, GME, ModernVBERT, Nemotron ve Qwen3-VL-Embedding.

**ColPali + BM25-Tesseract tam ızgarası** 5 alt küme × 49 koşulda mevcut. Kapıyı eğitmek ve test etmek için en temiz başlangıç noktası bu.

**V3 finance'ten çarpıcı bir örnek** (nDCG@5):

| Koşul | ColPali | BM25-Surya |
|---|---|---|
| Temiz | 0.429 | **0.501** |
| Defocus 4 | **0.119** | 0.031 |

Temizde metin kazanıyor, bulanıkta görsel. Hangi modalitenin daha iyi olduğu koşula göre yer değiştiriyor; kapının yakalaması gereken şey tam olarak bu.

## Kapı için sayfa kalitesi sinyalleri

- **OCR metni:** Yalnızca yeniden dağıtılabilir iki alt kümede (shiftproject, tatdqa) yayımlanıyor (`docs/release/PUBLIC_TREE.md`). Diğer alt kümeler için OCR metni paylaşılmıyor; kendimiz üretmemiz gerekir.
- **OCR güveni:** Paylaşılmıyor. Tesseract'ı CPU'da kendimiz çalıştırıp (`image_to_data`) elde etmemiz gerekir.
- **Görüntü sinyalleri** (bulanıklık için Laplacian varyansı, kontrast vb.): Görüntülerden hesaplanır.
  - shiftproject ve tatdqa için bozulmuş JPEG'ler Hugging Face'te hazır (1.277 sayfa × 48 koşul, 22.7 GiB).
  - Diğer alt kümeler loader ile, temiz sayfalardan deterministik olarak yeniden üretilebilir.
- **Kalibrasyon satırları:** `docs/calibration/calibration_raw.jsonl` (repoda, 9.100 satır). 175 sayfa için sayfa × koşul düzeyinde SSIM, MS-SSIM ve docTR CER değerleri içeriyor. Kapı sinyallerinin "gerçek okunabilirlik" ile ne kadar uyumlu olduğunu kontrol etmek için kullanılabilir.
- **qrels ve sorgular:** `scripts/export_corpus.py`, ViDoRe'nin sabitlenmiş sürümünden bunları dışa aktarıyor. Hugging Face erişimi gerekiyor.

## Proje planına etkisi

1. **Gün 2–5'in hesaplama yükü büyük ölçüde kalkıyor.**
   - Retrieval skorları hazır.
   - Kapı sinyallerinin bir kısmı (skor netliği, liste örtüşmesi) doğrudan matrislerden çıkıyor.
   - Görüntü ve OCR sinyalleri için CPU'da Tesseract ve OpenCV yeterli. İlk aşamada shiftproject + tatdqa, birkaç koşulla.
2. **Ana deney:** ColPali-v1.3 ile BM25-Tesseract, 5 alt küme × 49 koşul. Değerlendirme, Degradis'ten bağımsız kalması için **koşul bazında ayrılmış** (held-out corruption type) bir bölünmeyle yapılmalı.
3. **Önceki projeyle bağ:** ColPali-v1.3 ve Tomoro-ColQwen3-8B satırları önceki projedeki modellerle örtüşüyor.
4. **Bu skorlarla yapılamayanlar:**
   - PDF metin katmanı modalitesi: V3 finance'te OCR satırları var, metin katmanı satırı yok. Bunu kendimiz eklemeliyiz.
   - Telefon seti: Kendimiz toplamalıyız.

## Gerekli ağ erişimi

Ortamın şu an izin verdiği hostlar: github.com ve arxiv.org. Ayrıca şunlar gerekiyor:
- `zenodo.org`: skor matrisleri.
- `huggingface.co` ve dosyaların indirildiği CDN hostları: qrels, sorgular, temiz sayfalar ve shiftproject/tatdqa JPEG'leri.

### Güncelleme (aynı gün)
- Hugging Face erişimi çalışıyor. Veri setinde şunlar var: shiftproject ve tatdqa'nın bozulmuş JPEG'leri, 8 alt kümenin manifest dosyaları ve look-alike tar dosyası (362 MB). **Skor matrisleri Hugging Face'te yok, yalnızca Zenodo'da.**
- Zenodo, bulut ortamından gelen istekleri "unusual traffic" gerekçesiyle 403 ile reddediyor. Bu, ortamın ağ ayarından değil, sitenin kendisinden kaynaklanıyor.
- Seçenekler:
  - (a) Matris dosyalarını kendi bilgisayarından Zenodo'dan indirip erişilebilir bir yere koymak, örneğin kendi Hugging Face hesabında private bir dataset.
  - (b) ColPali ve BM25 skorlarını küçük bir alt kümede kendimiz yeniden üretmek. BM25 CPU'da hızlı çalışır; ColPali CPU'da yavaştır.
