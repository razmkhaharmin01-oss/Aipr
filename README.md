# ThermoRank Research

> **Decision-Centric Benchmarking of Protein Stability Predictors:** Does Uncertainty-Aware and Selective Ranking Improve the Selection of Stabilizing Mutations on Unseen Proteins?

پروژه پژوهشی ThermoRank به یک پرسش عملی پاسخ می‌دهد: وقتی یک پژوهشگر فقط می‌تواند **K جهش** را در آزمایشگاه آزمایش کند، کدام استراتژی رتبه‌بندی بیشترین تعداد جهش **واقعاً پایدارکننده** را در میان K گزینه برتر قرار می‌دهد؟

- **روش A — رتبه‌بندی ساده:** مرتب‌سازی بر پایه خروجی مدل (ΔΔG پیش‌بینی‌شده)
- **روش B — رتبه‌بندی آگاه از عدم‌قطعیت:** ensemble spread، اختلاف بین مدل‌ها، conformal
- **روش C — رتبه‌بندی انتخابی (selective ranking):** امکان انصراف از پیشنهادهای نامطمئن

هیچ‌یک از این سه روش از ابتدا برنده فرض نمی‌شود؛ پاسخ با داده تجربی و آمار پروتئین‌محور داده می‌شود.

## وضعیت پروژه

| مرحله | شرح | وضعیت |
| --- | --- | --- |
| 0 | بررسی علمی و امکان‌سنجی | ✅ کامل — [گزارش امکان‌سنجی](reports/FEASIBILITY_REPORT.md) |
| 1 | نصب محیط و smoke test مدل‌ها | ✅ کامل — بازتولید خروجی رسمی 2OCJ (۳۸۸۰/۳۸۸۰، max\|Δ\|<1e-3) + تأیید قرارداد علامت (D-012) |
| 2 | دریافت داده و ممیزی هم‌ارزی | ✅ کامل — ۶۶۹ جهش / ۹۴ پروتئین / ۹۴ ساختار؛ ممیزی رسمی: ۶/۹۴ پروتئین ≥30% identity با آموزش MegaScale → تحلیل اصلی روی ۸۸ پروتئین (D-013) |
| 3 | اجرای مدل‌ها و استخراج نتایج | ✅ کامل — ۹۴/۹۴ پروتئین، ۶۶۹/۶۶۹ جهش، ۰ خطا (هر دو بازو؛ D-014) |
| 4 | رتبه‌بندی و تحلیل عدم‌قطعیت | ✅ کامل — تحلیل یک‌باره پیش‌ثبت‌شده، صفر تغییر post-hoc (D-022)؛ ۴۷/۴۷ تست سبز |
| 5 | اتصال داده تجربی و اجرای benchmark | ✅ کامل — ارزیابی دقیقاً یک‌باره روی test (D-009) |
| 6 | تحلیل آماری، نمودارها و گزارش نهایی | ✅ کامل — [FINAL_REPORT](FINAL_REPORT.md) (2026-12-05) |

## نتیجه اصلی (۲۰۲۶-۱۲-۰۵ — پروژه تکمیل شد)

**نتیجه منفیِ معتبر و مطابق پیش‌ثبت (D-008):** رتبه‌بندی ساده ThermoMPNN روی پروتئین‌های ندیده به‌طور معنادار از تصادفی بهتر است (Enrichment@10 = ×4.37؛ P@10 = 0.70 [BCa 0.3–1.0])، اما:

- **عدم‌قطعیت proxy به انتخاب کمک نمی‌کند:** همبستگی u با خطا ناچیز است (ρ = 0.097) و تمام تفاوت‌های B−A غیرمعنادارند (بزرگ‌ترین p = 0.15؛ Wilcoxon پروتئین‌محور p = 0.157).
- **کانفورمال ۹۰٪ بیش‌ازحد محافظه‌کارانه است:** عرض میانگین بازه ۶.۱ kcal/mol → استراتژی C روی هر ۳۳۷ مورد test انصراف می‌دهد (پوشش ۰؛ خودِ پوشش بازه‌ها معتبر: 0.896 در برابر هدف 0.90).

جزئیات کامل: [FINAL_REPORT.md](FINAL_REPORT.md) — جدول کامل سنجه‌ها: `results/metrics_table.csv` — نمودار تصمیم‌محور: `figures/fig_patk_ab.svg`

## ساختار مخزن

```
Aipr/  (ThermoRank Research)
├── Agent.md                  # دستورالعمل دائمی ایجنت
├── README.md
├── FINAL_REPORT.md           # گزارش جامع (در طول پروژه به‌روز می‌شود)
├── requirements.txt          # pin شده پس از smoke test مرحله ۱
├── scripts/                  # download_data, stage1_smoke, homology_audit, run_inference, run_analysis
├── notebooks/                # نوت‌بوک Colab برای بازتولید GPU
├── src/thermorank/           # بسته پایتون: data, models, ranking, stats, uq
├── data/                     # دانلودشده با scripts/download_data.py (خارج از git)
├── vendor/ThermoMPNN/        # کد رسمی vendored (خارج از git؛ دانلود خودکار)
├── results/                  # خروجی‌های smoke test، ممیزی، پیش‌بینی‌ها، سنجه‌ها
├── figures/                  # نمودارهای نهایی
├── reports/                  # FEASIBILITY_REPORT، PROGRESS، DECISIONS، REFERENCES، FINAL_REPORT
└── tests/                    # تست‌های pytest
```

## اجرا

```bash
pip install -r requirements.txt          # torch CPU: پنجره پایین فایل
python scripts/download_data.py          # کد رسمی + وزن‌ها + S669 + ساختارها
python scripts/stage1_smoke.py           # اعتبارسنجی وزن + قرارداد علامت (D-012)
python scripts/homology_audit.py          # ممیزی هم‌ارزی (D-013)
python scripts/run_inference.py           # ThermoMPNN + ESM ensemble
python scripts/run_analysis.py            # استراتژی‌های A/B/C + سنجه‌ها + bootstrap
pytest tests/ -q                          # تست‌ها
```

محیط اجرای این نسخه: سندباکس CPU محلی (D-016). برای بازتولید GPU (ESM-1v 5-seed + بازاجرایی مستقل mmseqs2): نوت‌بوک `notebooks/`.

## اجزای علمی کلیدی (خلاصه)

| جزء | انتخاب | منبع |
| --- | --- | --- |
| مدل ساختاری اصلی | ThermoMPNN (GNN، transfer learning از ProteinMPNN) | Kuhlman-Lab/ThermoMPNN (PNAS 2024) |
| پایه توالی | ESM-2 ensemble {8M, 35M, 150M} zero-shot LLR (فقط رتبه‌بندی؛ LLR ≢ ΔΔG؛ D-014) | facebookresearch/esm |
| عدم‌قطعیت (proxy) | MC-dropout (۲۰ پاس) + اختلاف بین مدل‌ها؛ conformal کالیبره روی پروتئین‌های cal (D-005/D-017) | — |
| مجموعه کور بیرونی | S669 (۶۶۹ جهش / ۹۴ پروتئین؛ Pancotti 2022) | کپی رسمی مخزن ThermoMPNN (provenance یکسان) |
| ممیزی هم‌پوشانی | ۶/۹۴ پروتئین ≥30% identity با آموزش MegaScale → حذف از تحلیل اصلی | s669_vs_megascale_homologues.m8 (رسمی) |
| مدل‌های خارج از MVP | SPURS، BayeStab (ریسک‌های T1/T6 — طبق FEASIBILITY §9) | — |

## نکات

- گزارش‌ها به فارسی با اصطلاحات فنی انگلیسی نوشته می‌شوند.
- کد تولیدی این پروژه: مجوز MIT (اعلام پس از مرحله ۱). داده‌ها و کد vendored تابع مجوز منابع خودشان (ThermoMPNN: MIT؛ S669: Pancotti et al. 2022؛ ساختارها: RCSB).
