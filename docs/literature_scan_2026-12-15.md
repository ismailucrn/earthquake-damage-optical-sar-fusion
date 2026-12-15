# Güncel literatür taraması (15 Aralık 2026)

**Yöntem:** Önce web araması yapıldı, sonra arxiv.org erişimi açılınca kritik üç makalenin tam metni okundu: DVI, VLD-RAG ve Degradis. Ayrıca arXiv API'sinde tarih sırasına göre bir tarama yapıldı.

**Etiketler:**
- **tam metin**: doğrulandı, alıntı makaleden.
- **özet**: yalnızca abstract veya arama özeti okundu.

## Doğrulanan bulgular (tam metin)

### Degradis (arXiv 2612.20428, Aralık 2026, CC BY 4.0) — tam metin
- 12 bozulma tipi × 4 şiddet, 13.551 sayfa. 12 görsel retriever ve 3 OCR pipeline'ı test ediliyor.
- **Hibrit füzyon da denenmiş (keşifsel analiz).** Bulgu, bölüm 5: "Combining each visual system with Surya BM25 does not make retrieval more robust than its better component: in every condition reported here, the fused system falls below that component."
  - Defocus s4'te: görsel 0.602, OCR 0.364, RRF 0.483, min–max 0.496.
  - Ink bleed s4'te OCR daha iyi (0.949'a karşı 0.892). Min–max füzyon görselin üstüne çıkıyor ama OCR'ın 0.036 altında kalıyor.
  - Temiz sayfalarda füzyon 0.772–0.775, görsel 0.832.
  - Sonuç cümlesi: "**Untuned** hybrid retrieval inherits the weaker component's fragility under blur."
  - Makale bir kapı ya da adaptif füzyon önermiyor.
  - → Fikir A'nın tam motivasyonu bu: hangi modalitenin daha sağlam olduğu bozulma tipine göre değişiyor, sabit füzyon ise her zaman kaybediyor.
- **Her koşulun skorları saklanmış ve paylaşılmış:** "the stored scores of every run ... let anyone recompute every grid result in this paper without a GPU". Sorgu düzeyinde skorlar varsa, kapıyı GPU'suz eğitip değerlendirebiliriz. **Bu, projenin hesaplama riskini büyük ölçüde düşürür** (repoda kontrol edilmeli).
- Lisans: tatdqa ve shiftproject'in bozulmuş sayfaları Hugging Face'te hazır. Diğer alt kümeler loader ile yeniden üretiliyor.
- Kendi limitasyonları: bozulmalar sentetik ve tek tip, kıvrık sayfa veya kırışıklık yok. → Telefon setimiz bu boşluğu dolduruyor.
- Kod: github.com/utkarsh-lal/degradis

### VLD-RAG (arXiv 2607.24748) — tam metin
- Füzyon, sabit bir α ağırlığı ve sabit bir tutarsızlık cezası λ ile çalışan bir kural. Öğrenilmiyor ve kalite sinyali (OCR güveni, bulanıklık, metin katmanı) kullanmıyor.
- Bozuk ya da taranmış sayfalarda test edilmemiş. Veri setleri LongDocURL ve MMLongBench-Doc. Karşılaştırmalar düz bir RRF baseline'ı ile değil, M3DocRAG, MDocAgent ve MoLoRAG ile yapılmış.
- Gelecek iş: "explore adaptive fusion strategies that dynamically weight modalities based on **query characteristics**".
- → Fikir A'dan farkı: biz ağırlığı **sayfa durumuna** göre ve öğrenerek belirliyoruz. VLD-RAG'in anlaşma cezası bizde bir baseline ve ablation satırı olacak.

### Deferred Visual Ingestion (DVI, arXiv 2602.14162, Şubat 2026) — tam metin
- Önceki çelişki çözüldü: iddia makalede var. Bölüm 5.1: Bridge veri setinde (vektör PDF) metin füzyonu +21.3 puan, Steel'de (taranmış) −40.9 puan. Ayrıca: "the optimal strategy is not a document-level binary choice (fuse or not fuse), but rather a page-level adaptive decision." ve "The concrete implementation and validation of per-page OCR quality assessment are left for future work."
- Bağlam: endüstriyel mühendislik belgeleri. Her türden yalnızca bir belge var (83 sayfalık bir çelik kataloğu gibi). Füzyon, BM25 ile yapısal bir indeks arasında. ColPali füzyona dahil değil, sadece karşılaştırma için kullanılmış.
- → Fikir A'nın yaptığı tam olarak bu "gelecek iş": sayfa düzeyinde kalite değerlendirmesi, görsel retriever ile birlikte ve standart benchmark'larda. Hem güçlü bir motivasyon hem de açık bir öncelik kaynağı; raporda bu şekilde kaynak gösterilmeli.

### RetrievalRouter (arXiv 2608.25625) — özet
- Abstract'a göre router "learns, from the query text alone" hangi pipeline'ın kullanılacağını öğreniyor. Kodu açık: github.com/emrekuruu/retrieval-router.
- → Sorgu metnine bakan bir router baseline'ı olarak kullanılabilir. Bu, "sayfa durumu sinyali gerçekten bir şey katıyor mu" sorusunun doğrudan testi olur.

## Diğer ilgili çalışmalar (özet)

| Çalışma | Not |
|---|---|
| **MoR** (EMNLP 2025, 2506.15862) | Retrieval öncesi ve sonrası sinyallerle sorgu başına güven ağırlığı veriyor. Yalnızca metin üzerinde çalışıyor. Bizim skor netliği sinyalimize benziyor; baseline adayı. |
| **RobustVisRAG** (CVPR 2026) | Görsel bozulmalar altında RAG. Gerçek yeniden çekim (recapture) bozulmalarından oluşan Distortion-VisRAG veri setini ve bir "arındırma" yöntemi sunuyor. Veri seti, telefon setimize tamamlayıcı ya da alternatif olabilir. Erişilebilirliği kontrol edilmeli. |
| **Lost in OCR Translation?** (2505.05666) | Doğal olarak bozulmuş belgelerde görsel retrieval, OCR'dan daha kötü genelleşiyor (Degradis'in özetlediği şekliyle). |
| **Chaos in the Text** (2610.11816) | Retriever'lar metin temsillerine sistematik olarak daha yüksek skor veriyor. Füzyondan önce kalibrasyon gerekiyor. |
| **Found but Not Read** (2610.02880) | OCR metni, PDF'in metin katmanından zayıf. V3 finance'te metin katmanını kullanma kararını destekliyor. |
| **RidgeRank** (2609.34192) | Reranker ve retriever skorlarını kapalı formdaki bir kuralla birleştiriyor. Reranking için; bizim işimizle doğrudan örtüşmüyor. |
| **Capability-Routed Visual Retrieval** (2609.13268) | Düşük DPI'lı taramaları kalan iş olarak listeliyor. |
| **UNIDOC-BENCH** (2510.03663) | Metin tabanlı RAG 0.619, görüntü tabanlı 0.527. Hangisinin kazanacağı veri setine bağlı. |
| **GQR** (2510.05038) | Test zamanında optimizasyonla hibrit retrieval. Önceki notta "kalite sinyali kullanmıyor" denmişti. |
| Hybrid-vector retrieval for visually rich documents (ACL 2026 Findings) | Yalnızca künyesi görüldü. Kontrol edilmeli. |

**Son haftaların arXiv taraması:** Aşağıdaki sorgular, yayın tarihine göre sıralanarak çalıştırıldı:
- "visual document retrieval" + fusion/hybrid/routing/gating
- ColPali + OCR/degraded/scanned
- retrieval + degradation/corruption + fusion/router/gate

Aralık 2026'da, sayfa kalitesine bakan bir kapı ya da adaptif füzyon öneren bir makale **bu sorgularla bulunamadı**. Bu, böyle bir makalenin olmadığını garanti etmez. Google Scholar ve ACL Anthology taranmadı.

## Fikir A için sonuçlar

1. **Yenilik iddiası (güncel):** Sayfa durumuna bakan (OCR güveni, okunabilirlik, bulanıklık, metin katmanı var/yok veya tutarsız) ve öğrenilen bir kapı, görsel ile metin aramayı sorgu ve sayfa bazında ağırlıklandırıyor. İlgili çalışmalarla ilişkisi:
   - DVI bunu açıkça gelecek iş olarak bırakmış.
   - Degradis sabit füzyonun başarısız olduğunu ölçmüş, ama çözüm önermemiş.
   - VLD-RAG sabit bir kural kullanıyor; RetrievalRouter yalnızca sorgu metnine bakıyor.
2. **Baseline ve ablation:** yalnız görsel; yalnız BM25; RRF; min–max füzyon; VLD-RAG tarzı anlaşma cezası; RetrievalRouter tarzı sorgu-metni router'ı; MoR tarzı skor/QPP ağırlığı; oracle.
3. **Skor kalibrasyonu:** Chaos in the Text bulgusu yüzünden rank tabanlı füzyon ya da normalize edilmiş skorlar kullanılmalı.
4. **Plan değişikliği:** Degradis'in paylaştığı skorlar ve loader'ı kullanılırsa Gün 2–5'in hesaplama yükü ciddi şekilde azalır. Kendi bozulma pipeline'ımızı yazmaya gerek kalmaz.
5. **Riskler:**
   - Degradis'in paylaşılan skorları sorgu düzeyinde olmayabilir (kontrol edilmeli).
   - Füzyon yalnız Surya BM25 ile denenmiş; PDF metin katmanıyla durum farklı olabilir.

## Açık doğrulama listesi

- [x] DVI 2602.14162: sayılar ve gelecek iş ifadesi (tam metin)
- [x] VLD-RAG 2607.24748: sabit kural, kalite sinyali yok, bozuk sayfa testi yok (tam metin)
- [x] Degradis 2612.20428: kapı önerisi yok, füzyon sonuçları, lisans (tam metin)
- [x] Aralık 2026 arXiv taraması (yalnızca API, belirli sorgularla)
- [ ] Degradis reposu: sorgu düzeyinde skorlar ve OCR metinleri paylaşılmış mı? (github.com erişilebilir)
- [ ] RetrievalRouter tam metin ve kodu
- [ ] RobustVisRAG / Distortion-VisRAG veri setinin erişilebilirliği
- [ ] ACL 2026 Findings hybrid-vector makalesi
- [ ] Google Scholar ve ACL Anthology taraması
