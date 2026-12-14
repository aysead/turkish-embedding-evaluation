# Türkçe Erişim ve NLI için BİLGE Gömme Modeli: Ampirik Bir Değerlendirme

> **Built with Bilge** — https://bilge.gov.tr/license · *Bilge ile geliştirilmiştir*
>
> Bu depo, açık ağırlıklı `Bilge-embedding-1B` modelinin **bağımsız, üçüncü taraf** bir değerlendirmesidir; TÜBİTAK veya TÜBİTAK BİLGEM ile ilişkili değildir, onlar tarafından onaylanmamıştır. Depoda model ağırlığı, üçüncü taraf veri seti metni veya gömme (embedding) önbelleği **yoktur**; her şey resmî kaynaklardan, sabitlenmiş sürümlerle indirilir.

Ayrıntılı İngilizce sürüm: [README.md](README.md)

## Neden?
Türkçe sondan eklemeli bir dildir: "kim kime ne yaptı" bilgisi büyük ölçüde eklerle (-ı/-i, -a/-e, -dan/-den, edilgenlik, olumsuzluk) taşınır ve sözcük sırası serbesttir. Türkçe odaklı gömme modellerinin, gerçekte kullanıldıkları görevlerde — **erişim** ve **cümle çifti çıkarımı (NLI)** — hem sözcüksel (BM25) hem de güçlü çok dilli bir taban çizgisine (mE5-small) karşı sınanması gerekir.

## Ne ölçüldü?
- **Erişim (XQuAD-tr, 623 test sorusu, 1.171 cümle):** BM25 (kelime / ilk-5-harf), mE5-small, BİLGE-1B ve eşit ağırlıklı RRF melezi. Metrikler: MRR, Recall@k; %95 güven aralıkları paragraf-küme bootstrap ile.
- **NLI probu:** BİLGE/mE5 vektörleri donuk; üstüne `[u, v, |u−v|, u⊙v]` özellikleriyle lojistik regresyon, TrGLUE-MNLI üzerinde eğitilir; TrMNLI ve (dağılım dışı) XNLI-tr üzerinde macro-F1, karışıklık matrisleri, kalibrasyon.
- **Rol değişimi (KEŞİF AMAÇLI):** özgün çalışmada kullanılan 480 **otomatik üretilmiş**, insanlarca **doğrulanmamış** minimal çift; yazarlık/yeniden dağıtım hakları doğrulanana kadar **depoda dağıtılmaz**, yalnızca toplu sonuçlar referans olarak verilir.

**BİLGE bir gömme modelidir; hazır bir NLI sınıflandırıcısı değildir.** NLI sonuçları, donuk vektörler üzerine eğitilen küçük doğrusal bir katmandan gelir.

## Sonuçlar (test)
| Erişim (cümle düzeyi) | MRR |
|---|---|
| BM25 ilk-5-harf | 0,787 |
| mE5-small | 0,816 |
| **BİLGE-1B** | **0,859** |
| RRF melezi (BM25 + BİLGE) | 0,838 |

| NLI probu (macro-F1) | TrMNLI mismatched | XNLI-tr test |
|---|---|---|
| mE5 + LR | 0,790 | 0,531 |
| **BİLGE + LR** | **0,872** | **0,578** |
| mDeBERTa (göreve özel eğitilmiş, referans) | 0,838 | 0,807 |

- Eşit ağırlıklı BM25+BİLGE melezi BİLGE'nin tek başına performansından **düşüktür** (0,838 < 0,859).
- Probun dağılım dışı (XNLI-tr) başarısı ≈ 0,3 macro-F1 düşer; düşüşün çoğu veri seti zorluğu ve varsayım-tek-başına (hypothesis-only) kısayollarıyla ilişkilidir (`docs/GENERALIZATION.md`).
- Rol değişimi sonuçları (kosinüs çift doğruluğu ≈ 0,55) **keşif amaçlıdır**; otomatik üretilmiş, doğrulanmamış örneklere dayanır, insan etiketine göre doğruluk **değildir**.
- Erişim kazancının **uçtan uca RAG cevap doğruluğunu artırdığı gösterilmemiştir** (200 soruluk eşleşmiş denemede 0,310 → 0,340, %95 GA [−0,047; 0,105]).

## Sınırlılıklar ve veri sızıntısı uyarısı
BİLGE'nin eğitim verisi açıklanmamıştır. XQuAD/SQuAD, TrGLUE-MNLI, XNLI ve SNLI-TR herkese açık veri setleridir; bunların (veya İngilizce kaynaklarının) BİLGE veya mE5 eğitim verisinde bulunup bulunmadığı **ne doğrulanabilir ne de dışlanabilir**. Sonuçlar temiz bir "eğitim dışı" genelleme tahmini değil, herkese açık ölçütler üzerindeki ilişkilerdir. Diğer sınırlılıklar: tek küçük erişim derlemi, tek tohum/bölünme, doğrusal prob, doğrulanmamış rol-değişimi öğeleri.

## Kurulum ve çalıştırma
```bash
python -m venv .venv            # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
hf auth login                   # BİLGE erişimi kısıtlıdır: önce Hub'daki lisansı kabul edin
pytest tests
python experiments/run_retrieval.py
python experiments/run_nli.py
python experiments/run_role_reversal.py   # isteğe bağlı: kendi örneklerinizi data/role_reversal/items.jsonl içine koyun
python experiments/make_report.py
```
Donanım: NVIDIA RTX 4000 Ada (20 GB) üzerinde geliştirilip doğrulandı. Erişim ≈ 4 GB VRAM ve birkaç dakika; NLI probu için ≥ 16 GB VRAM önerilir (`docs/REPRODUCIBILITY.md`).

## Lisanslar
Bu deponun kendi lisansı: özgün kaynak kod — **Apache-2.0** (`LICENSE`); özgün doküman, şekil ve toplu sonuç dosyaları — **CC BY 4.0** (`LICENSE-docs.txt`). Telif hakkı 2026 Ayşe Asena DAĞCI. Üçüncü taraf modeller ve veri setleri kendi lisanslarında kalır ve depoda dağıtılmaz (`docs/LICENSES.md`). BİLGE: Bilge Community License 1.0; mE5 ve mDeBERTa: MIT; XQuAD ve TrGLUE: CC BY-SA 4.0; **XNLI: CC BY-NC 4.0 (ticari olmayan)**. Lütfen özgün çalışmalara atıf yapın (bkz. README.md, bölüm 9).
