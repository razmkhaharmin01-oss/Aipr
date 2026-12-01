# PROGRESS.md — گزارش پیشرفت

> فایل زنده؛ پایان هر مرحله اینجا ثبت می‌شود (پروتکل Agent.md §7).

## وضعیت فعلی

| مورد | مقدار |
| --- | --- |
| آخرین مرحله تکمیل‌شده | ۲ — داده و ممیزی هم‌ارزی ✅ (2026-12-01) |
| مرحله فعال | ۳ — اجرای مدل‌ها (ThermoMPNN + ESM ensemble) |
| شاخه | main |
| حکم مرحله صفر | **GO مشروط به ۸ اصلاح** — FEASIBILITY_REPORT §13 |
| محیط اجرا (D-016) | سندباکس CPU محلی (۲ هسته، ۳GB RAM) + مسیر Colab برای بازتولید GPU |

## ریسک‌های باز (ورودی مرحله ۳)

| ID | ریسک | کاهش ریسک |
| --- | --- | --- |
| T1 | ناسازگاری محیط SPURS | از MVP حذف شد (طبق FEASIBILITY §9؛ D-004 مشروط) |
| T6 | کهنه بودن کد BayeStab | از MVP حذف شد (طبق FEASIBILITY §9؛ D-004 مشروط) |
| (کاهش‌یافته) T4 | قرارداد علامت | ✅ تأیید و حل شد — D-012 (ρ=+0.70 با −DDG؛ بازتولید 2OCJ ۳۸۸۰/۳۸۸۰) |
| (کاهش‌یافته) T5 | هم‌پوشانی S669↔MegaScale | ✅ ممیزی رسمی: ۶/۹۴ پروتئین → حذف از تحلیل اصلی (D-013) |
| جدید | RAM محدود (۳GB) برای ESM-2 150M | بارگذاری یک‌به‌یک مدل‌ها + checkpoint هر پروتئین |

---

## مرحله صفر — بررسی علمی و امکان‌سنجی — ✅ (2026-12-01)

### شرح
مرور ادبیات، ممیزی منابع داده، ارزیابی مدل‌ها، تحلیل شکاف پژوهشی، طراحی آماری اولیه و بررسی امکان‌سنجی فنی. **هیچ آزمایشی اجرا نشد و هیچ نتیجه‌ای تولید نشد** (طبق قانون صداقت — پیش‌ثبت D-007 پیش از هر ارزیابی انجام شد).

### اقدامات انجام‌شده
1. **بررسی مخزن** (GitHub API): کاملاً خالی (0 کامیت / 0 شاخه / 0 فایل) → راه‌اندازی با مستندات پایه؛ هیچ فایل قبلی بازنویسی نشد.
2. **مرور ادبیات** (~۲۰ پرس‌وجو + بازکردن مستقیم صفحات/مخزن‌ها): مدل‌ها (ThermoMPNN، SPURS، BayeStab، ESM، UniStab، DDGemb، RaSP، PMSPcnn، SA-MPNN)، داده (MegaScale، FireProtDB، ProThermDB، ThermoMutDB، S669، protddg-bench، ProteinGym)، روش (Greenman UQ، Ding 2026، TALK، conformal).
3. **تأیید فنی ThermoMPNN** (مستقیم از مخزن رسمی Kuhlman-Lab): وزن عمومی، اسکریپت‌های رسمی، dataset_splits/.
4. **تحلیل شکاف** با موقعیت‌یابی صادقانه نسبت به نزدیک‌ترین کار (Ding 2026 — دامنه fitness، نه ΔΔG).
5. **مستندسازی و commit**.

### خروجی‌ها (کامیت‌های مرحله صفر)
| SHA | پیام |
| --- | --- |
| 342cbe5 | Initial commit (auto-init) |
| 8cf305d | stage 0: initialize repository (README, Agent instructions, FINAL_REPORT skeleton) |
| f02bec9 | stage 0: add feasibility report and referenced sources |
| (مرحله صفر، ادامه) | stage 0: add pre-registration decision log, progress log and directory skeletons |

---

## مرحله ۱ — محیط و smoke test — ✅ (2026-12-01)

### شرح
راه‌اندازی محیط اجرا، اعتبارسنجی وزن رسمی ThermoMPNN، بازتولید خروجی رسمی 2OCJ، و راستی‌آزمایی قرارداد علامت/موقعیت پیش از هر ارزیابی نهایی (D-007/D-012). **هیچ سنجه‌ای از مجموعه تست محاسبه نشد.**

### اقدامات و یافته‌ها
1. **محیط (D-016):** سندباکس Linux CPU (۲ هسته، ۳GB RAM). torch 2.15.0+cpu، fair-esm 2.0.0، biopython 1.86 (pin در requirements.txt). انحراف از Colab ثبت شد؛ نوت‌بوک Colab برای بازتولید GPU.
2. **دریافت کد/وزن رسمی:** مخزن رسمی Kuhlman-Lab/ThermoMPNN از طریق jsDelivr/آینه (Zenodo مسدود). وزن `thermoMPNN_default.pt` با تطبیق اندازه دقیق (38,894,003 bytes = GitHub-reported) اعتبارسنجی شد.
3. **بازتولید خروجی رسمی 2OCJ (معیار پذیرش):** ادپتور ما (بدون هیچ تغییری در مدل/کانفیگ رسمی) خروجی رسمی `ThermoMPNN_inference_2OCJ.csv` را بازتولید کرد: **۳۸۸۰/۳۸۸۰ جهش، max|Δ|=5.9e-4، mean|Δ|=1.0e-4** (نویز float GPU→CPU). → وزن + ادپتور + قرارداد خروجی مدل تأیید شد.
4. **راستی‌آزمایی قرارداد علامت (D-012):** ۴ شاهد مستقل → `s669_clean_dir.csv` مثبت=پایدارکننده ذخیره می‌کند؛ بارگذاری با `flip_sign=True`. ρ(pred, −DDG)=+0.70 روی ۸ پروتئین (۷۴ جهش)؛ سازگار با کارایی منتشرشده مقاله.
5. **نگاشت موقعیت:** منطق رسمی ddgBenchDataset (author resn + gap contingency) پیاده و تأیید شد (۷۰ official_index + ۴ official_gap_hack + ۰ unmapped روی نمونه).
6. ثبت D-012 تا D-017 در DECISIONS.md.

### فایل‌ها
`src/thermorank/models/` (thermompnn.py، esm_zeroshot.py، vendor.py)، `scripts/download_data.py`، `scripts/stage1_smoke.py`، `results/stage1_smoke.json`. commit: 7dc8f6d.

**معیار پذیرش مرحله ۱:** ✅ PASS (بازتولید 2OCJ < 1e-3 + جهت علامت تأیید + ثبت مستندات + commit).

---

## مرحله ۲ — داده و ممیزی هم‌ارزی — ✅ (2026-12-01)

### شرح
دریافت مجموعه کور S669، ساختارها و ممیزی الزامی هم‌پوشانی با داده آموزشی (D-006).

### اقدامات و یافته‌ها
1. **S669:** ۶۶۹ جهش تک‌نقطه‌ای در ۹۴ پروتئین (کپی رسمی `data_all/testing/s669_clean_dir.csv` از مخزن رسمی ThermoMPNN — provenance: Pancotti et al. 2022, DOI 10.1093/bib/bbab555؛ Zenodo از محیط مسدود است). قرارداد علامت: D-012.
2. **ساختارها:** ۹۴/۹۴ فایل PDB از RCSB (files.rcsb.org).
3. **ممیزی هم‌ارزی (D-013):** با فایل رسمی مؤلفان (`s669_vs_megascale_homologues.m8`): **۶/۹۴ پروتئین** هومولوگ ≥30% با آموزش MegaScale (1DIV, 1O6X, 2HBB, 2RPN, 2WQG, 5VP3؛ ۴ مورد ≥97%). → تحلیل اصلی روی **۸۸ پروتئین بدون هومولوگ**؛ حساسیت روی ۹۴. نتیجه در `results/homology_audit.json`. commit: 65c5f0b.

### فایل‌ها
`scripts/homology_audit.py`، `results/homology_audit.json`، داده‌ها (خارج از git: data/raw, data/structures).

**معیار پذیرش مرحله ۲:** ✅ (۶۶۹ رکورد معتبر + ۹۴/۹۴ ساختار + ممیزی انجام و ثبت شد).

---

## قدم بعدی — مرحله ۳: اجرای مدل‌ها
1. ThermoMPNN روی ۸۸+۶ پروتئین: پاس قطعی + MC-dropout (۲۰ پاس، proxy — D-005) → `results/cache/tm_predictions.csv`.
2. ESM-2 ensemble {8M, 35M, 150M} (WT-marginal — D-015) → `results/cache/esm_llr.csv`.
3. ثبت PROGRESS و commit.
