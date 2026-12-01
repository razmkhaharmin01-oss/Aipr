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
| 1 | نصب محیط و smoke test مدل‌ها | ⬜ |
| 2 | دریافت ساختار و تولید جهش‌های تک‌نقطه‌ای | ⬜ |
| 3 | اجرای مدل‌ها و استخراج نتایج | ⬜ |
| 4 | رتبه‌بندی و تحلیل عدم‌قطعیت | ⬜ |
| 5 | اتصال داده تجربی و اجرای benchmark | ⬜ |
| 6 | تحلیل آماری، نمودارها و گزارش نهایی | ⬜ |

## ساختار مخزن

این مخزن ریشه پروژه ThermoRank است (پوشه `reports/` و اسکلت زیر در همین مرحله ایجاد شد):

```
Aipr/  (ThermoRank Research)
├── Agent.md                  # دستورالعمل دائمی ایجنت
├── README.md
├── FINAL_REPORT.md           # گزارش جامع (در طول پروژه به‌روز می‌شود)
├── requirements.txt          # (از مرحله 1)
├── notebooks/                # 01_data_exploration … 05_final_analysis (از مرحله 2)
├── src/                      # data_loader, model_runner, ranking, uncertainty, evaluation
├── data/                     # داده‌های دانلودشده (در صورت حجیم بودن، خارج از git)
├── results/                  # خروجی خام مدل‌ها و benchmark
├── figures/                  # نمودارهای نهایی
├── reports/
│   ├── FEASIBILITY_REPORT.md # ✅ مرحله 0
│   ├── PROGRESS.md           # گزارش پیشرفت
│   ├── DECISIONS.md          # ثبت تصمیم‌های علمی/فنی
│   └── REFERENCES.md        # منابع با DOI/URL و وضعیت تأیید
└── tests/                    # تست‌های واحد (از مرحله 2)
```

## اجزای علمی کلیدی (خلاصه)

| جزء | انتخاب | منبع |
| --- | --- | --- |
| مدل ساختاری اصلی | ThermoMPNN (GNN، transfer learning از ProteinMPNN) | Kuhlman-Lab/ThermoMPNN |
| مدل دوم (مشروط به محیط) | SPURS (LM + inverse folding) | luo-group/SPURS |
| عدم‌قطعیت ذاتی (مشروط) | BayeStab (BNN+GNN) | HongzhouTang/BayeStab |
| پایه توالی | ESM zero-shot LLR (فقط رتبه‌بندی؛ LLR ≢ ΔΔG) | facebookresearch/esm |
| داده اصلی | MegaScale (1,841,285 اندازه‌گیری ΔΔG) | RosettaCommons/MegaScale (HuggingFace) |
| مجموعه کور بیرونی | S669 (669 جهش) | Pancotti et al. 2022 / Zenodo |
| داده curated | FireProtDB 2.0، ProThermDB، ThermoMutDB | لینک‌ها در REFERENCES.md |

## اجرا

MVP برای **Google Colab** طراحی می‌شود (فقط inference؛ آموزش مدل لازم نیست). دستور اجرا پس از مرحله 1 در همین بخش ثبت می‌شود.

## نکات

- گزارش‌ها به فارسی با اصطلاحات فنی انگلیسی نوشته می‌شوند و در صورت نیاز می‌توانند به انگلیسی کامل تبدیل شوند.
- مجوز کد تولیدی این پروژه پس از مرحله 1 اعلام می‌شود (پیشنهاد: MIT). داده‌های بیرونی تابع مجوز منابع خودشان هستند.
