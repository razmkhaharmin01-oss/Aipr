# PROGRESS.md — گزارش پیشرفت

> فایل زنده؛ پایان هر مرحله اینجا ثبت می‌شود (پروتکل Agent.md §7).

## وضعیت فعلی

| مورد | مقدار |
| --- | --- |
| آخرین مرحله تکمیل‌شده | صفر — بررسی علمی و امکان‌سنجی ✅ (2026-12-01) |
| مرحله فعال | ۱ — راه‌اندازی محیط و smoke test (در انتظار تأیید کارفرما) |
| شاخه | main |
| حکم مرحله صفر | **GO مشروط به ۸ اصلاح** — FEASIBILITY_REPORT §13 |

## ریسک‌های باز (ورودی مرحله ۱)

| ID | ریسک | کاهش ریسک |
| --- | --- | --- |
| T1 | ناسازگاری محیط SPURS (py3.7/torch1.12) با Colab ۲۰۲۶ | شاخه رسمی fix/py311-inference-beta؛ در صورت شکست، حذف SPURS از MVP |
| T4 | قرارداد علامت/واحد منابع داده | راستی‌آزمایی با جهش‌های مرجع در مرحله ۱ (D-007) |
| T5 | هم‌پوشانی احتمالی S669 ↔ داده آموزشی MegaScale | ممیزی mmseqs2 @30% در مرحله ۲ (D-006) |
| T6 | کهنه بودن کد BayeStab | بررسی سریع؛ در صورت شکست، حذف از MVP |

---

## مرحله صفر — بررسی علمی و امکان‌سنجی — ✅ (2026-12-01)

### شرح
مرور ادبیات، ممیزی منابع داده، ارزیابی مدل‌ها، تحلیل شکاف پژوهشی، طراحی آماری اولیه و بررسی امکان‌سنجی فنی. **هیچ آزمایشی اجرا نشد و هیچ نتیجه‌ای تولید نشد** (طبق قانون صداقت — پیش‌ثبت D-007 پیش از هر ارزیابی انجام شد).

### اقدامات انجام‌شده
1. **بررسی مخزن** (GitHub API): کاملاً خالی (0 کامیت / 0 شاخه / 0 فایل) → راه‌اندازی با مستندات پایه؛ هیچ فایل قبلی بازنویسی نشد.
2. **مرور ادبیات** (~۲۰ پرس‌وجو + بازکردن مستقیم صفحات/مخزن‌ها):
   - مدل‌ها: ThermoMPNN (PNAS 2024)، ThermoMPNN-D (2024)، SPURS (Nat Commun 2025)، BayeStab (Protein Sci 2022)، ESM zero-shot، UniStab، DDGemb، RaSP، PMSPcnn، SA-MPNN
   - داده: MegaScale (Nature 2023 — 1,841,285 اندازه‌گیری)، FireProtDB 2.0، ProThermDB، ThermoMutDB 2.0، S669 (Pancotti 2022)، protddg-bench، ProteinGym
   - روش/ارزیابی: Greenman UQ benchmark (FLIP)، Ding 2026 decision benchmarking (ProteinGym)، TALK (arXiv 2611.11141)، conformal prediction (Fannjiang PNAS 2022؛ Ding 2024)
3. **تأیید فنی ThermoMPNN** (مستقیم از مخزن رسمی): Colab رسمی بدون نصب، models/thermoMPNN_default.pt، اسکریپت‌های custom_inference.py / SSM.py / thermompnn_benchmarking.py، dataset_splits/، محیط conda/uv شامل mmseqs2.
4. **تأیید SPURS** (مخزن رسمی): مجوز MIT، چک‌پوینت‌های HuggingFace (megascale / domainome)، ریسک محیط py3.7 + torch 1.12.
5. **تحلیل شکاف** با موقعیت‌یابی صادقانه نسبت به نزدیک‌ترین کار (Ding 2026 — دامنه fitness، نه ΔΔG).
6. **مستندسازی و commit** (فهرست پایین).

### یافته‌های کلیدی
- **حکم: GO مشروط به ۸ اصلاح** (اسکوپ تک‌جهشی، عنوان v2، ground truth فقط ΔΔG، مدل‌های MVP، برچسب صادقانه عدم‌قطعیت + conformal، ممیزی هم‌ارزی، پیش‌ثبت آستانه‌ها، پذیرش نتیجه منفی).
- شکاف پژوهشی واقعی اما باریک؛ نوآوری باید «دامنه‌محور» بیان شود (پایداری ترمودینامیکی + مدل‌های آماده ΔΔG + selective ranking + bootstrap پروتئین‌محور).
- داده کافی: MegaScale 1.84M + S669 (کور) + FireProtDB 2.0 + ProThermDB + ThermoMutDB.
- فنی: فقط inference، بدون آموزش مدل؛ Colab رسمی ThermoMPNN موجود؛ برآورد کل < ~10 GPU-hour.

### خروجی‌ها (commit ها)
| SHA | پیام |
| --- | --- |
| 342cbe5 | Initial commit (auto-init) |
| 8cf305d | stage 0: initialize repository (README, Agent instructions, FINAL_REPORT skeleton) |
| f02bec9 | stage 0: add feasibility report and referenced sources |
| (جاری) | stage 0: add pre-registration decision log, progress log and directory skeletons |

فایل‌های تولیدشده: README.md، Agent.md، FINAL_REPORT.md، reports/FEASIBILITY_REPORT.md، reports/REFERENCES.md، reports/DECISIONS.md، reports/PROGRESS.md، اسکلت دایرکتوری‌ها (notebooks/، src/، data/، results/، figures/، tests/)، .gitignore، requirements.txt (placeholder).

### قدم بعدی — مرحله ۱: راه‌اندازی محیط و smoke test
1. راه‌اندازی محیط ThermoMPNN (اولویت: Colab رسمی؛ برای batch محیط conda/uv).
2. انتخاب ۲ پروتئین S669 دارای ساختار PDB → دانلود ساختار از RCSB.
3. اجرای custom_inference.py (site-saturation) روی هر دو → ذخیره CSV در results/.
4. راستی‌آمایی قرارداد علامت خروجی با ≥۳ جهش مرجع → ثبت در DECISIONS.md (بخش مرحله ۱).
5. ثبت PROGRESS.md و commit.

**معیار پذیرش مرحله ۱:** CSV معتبر (protein, mutation, ddG) برای هر دو پروتئین + تأیید قرارداد علامت + ثبت مستندات + commit موفق.
