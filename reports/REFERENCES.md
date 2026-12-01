# REFERENCES.md — منابع معتبر با وضعیت تأیید

**وضعیت‌ها:**
- ✅ = در مرحله صفر (2026-12-01) با جستجوی وب/بازکردن مستقیم صفحه یا مخزن تأیید شد (عنوان، نویسنده، محل، لینک).
- ◑ = مرجع شناخته‌شده؛ DOI/جزئیات دقیق در مرحله ۱ تکمیل و بازبینی می‌شود (تا پیش از تکمیل، به‌عنوان «در حال تأیید» استفاده شود).

## 1) مدل‌های پیش‌بینی پایداری (ΔΔG)

1. ✅ **ThermoMPNN** — Dieckhaus H, Brocidiacono M, Randolph NZ, Kuhlman B. *Transfer learning to leverage larger datasets for improved prediction of protein stability changes upon point mutations.* PNAS 2024;121(6):e2314853121. DOI: [10.1073/pnas.2314853121](https://doi.org/10.1073/pnas.2314853121) | مخزن: [Kuhlman-Lab/ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN) | [Colab رسمی](https://colab.research.google.com/drive/1OcT4eYwzxUFNlHNPk9_5uvxGNMVg3CFA)
2. ✅ **ThermoMPNN-D** — Dieckhaus H, et al. *Protein stability models fail to capture epistatic interactions of double point mutations.* bioRxiv 2024. DOI: [10.1101/2024.08.20.608844](https://www.biorxiv.org/content/10.1101/2024.08.20.608844v1) | مخزن: [Kuhlman-Lab/ThermoMPNN-D](https://github.com/Kuhlman-Lab/ThermoMPNN-D) | [Colab](https://colab.research.google.com/github/Kuhlman-Lab/ThermoMPNN-D/blob/main/ThermoMPNN-D.ipynb)
3. ✅ **SPURS** — Li Z, Luo Y. *Generalizable and scalable protein stability prediction with rewired protein generative models.* Nature Communications 2025. DOI: [10.1038/s41467-025-67609-4](https://doi.org/10.1038/s41467-025-67609-4) | preprint: [bioRxiv 2025.02.13.638154](https://www.biorxiv.org/content/10.1101/2025.02.13.638154v1) | مخزن: [luo-group/SPURS](https://github.com/luo-group/SPURS) (MIT)
4. ✅ **BayeStab** — Wang S, et al. *BayeStab: Predicting effects of mutations on protein stability with uncertainty quantification.* Protein Science 2022. DOI: [10.1002/pro.4467](https://onlinelibrary.wiley.com/doi/10.1002/pro.4467) | مخزن: [HongzhouTang/BayeStab](https://github.com/HongzhouTang/BayeStab) | [PMC9601791](https://pmc.ncbi.nlm.nih.gov/articles/PMC9601791)
5. ✅ **DDGemb** — Savojardo C, et al. *DDGemb: predicting protein stability change upon single- and multi-point variations with embeddings and deep learning.* 2025. [PMC11783275](https://pmc.ncbi.nlm.nih.gov/articles/PMC11783275) | مجموعه‌های مرجع: [ddgemb.biocomp.unibo.it](https://ddgemb.biocomp.unibo.it/ddgemb/datasets)
6. ✅ **UniStab** — *A unified predictor of protein stability changes across all mutation types via implicit structure learning.* 2025. [PMC13458449](https://pmc.ncbi.nlm.nih.gov/articles/PMC13458449) (استفاده از سنجه top-k% accuracy)
7. ✅ **RaSP** — Blaabjerg LM, et al. *Rapid protein stability prediction using deep learning representations.* 2023. [مخزن رسمی](https://github.com/KULL-Centre/_2022_ML-ddG-Blaabjerg) | [مستند دانشگاه کمبریج](https://www.repository.cam.ac.uk/items/c0a5ae15-97df-433f-84dc-e352ad2c787d)
8. ✅ **PMSPcnn** — Sun X, et al. *PMSPcnn: Predicting protein stability changes upon single point mutations with convolutional neural network.* Structure 2024. [لینک ناشر](https://www.sciencedirect.com/science/article/pii/S0969212624000546)
9. ✅ **SA-MPNN** — *A Sequence-Aware ThermoMPNN for Accurate Prediction of Mutational Effects on Protein Thermodynamic Stability.* ACS JCIMD. [لینک ناشر](https://pubs.acs.org/jcisd8/article/66/17/10770/5361513/SA-MPNN-A-Sequence-Aware-ThermoMPNN-for-Accurate)
10. ✅ **Zero-shot thermostability** — *Zero-Shot Transfer of Protein Sequence Likelihood Models to Thermostability Prediction.* bioRxiv 2023. DOI: [10.1101/2023.07.17.549396](https://www.biorxiv.org/content/10.1101/2023.07.17.549396v1.full-text)
11. ◑ **ESM-1v / ESM-2** — فریم‌ورک facebookresearch/esm: [github.com/facebookresearch/esm](https://github.com/facebookresearch/esm) ✅ | ارجاعات علمی ESM-2 (Lin et al., Science 2023) و ESM-1v در مرحله ۱ تکمیل می‌شود.

## 2) مجموعه‌داده‌ها

12. ✅ **MegaScale** — Tsuboyama K, et al. *Mega-scale experimental analysis of protein folding stability in biology and design.* Nature 2023;620:434–444. DOI: [10.1038/s41586-023-06328-6](https://doi.org/10.1038/s41586-023-06328-6) | دیتاست: [HuggingFace/RosettaCommons/MegaScale](https://huggingface.co/datasets/RosettaCommons/MegaScale) (1,841,285 اندازه‌گیری) | [Zenodo 10.5281/zenodo.7401274](https://doi.org/10.5281/zenodo.7401274)
13. ✅ **FireProtDB** — Stourac J, et al. *FireProtDB: database of manually curated protein stability data.* NAR 2021;49(D1):D319. [مقاله](https://academic.oup.com/nar/article/49/D1/D319/5964070) | سایت: [loschmidt.chemi.muni.cz/fireprotdb](https://loschmidt.chemi.muni.cz/fireprotdb) (خروجی CSV) | **FireProtDB 2.0** — Musil M, et al. 2025. [PMC12807726](https://pmc.ncbi.nlm.nih.gov/articles/PMC12807726) | [HF/RosettaCommons/FireProtDB2](https://huggingface.co/datasets/RosettaCommons/FireProtDB2)
14. ✅ **ProThermDB** — Nikam R, et al. *ProThermDB: thermodynamic database for proteins and mutants revisited after 15 years.* NAR 2021;49(D1):D420–D424. [مقاله](https://academic.oup.com/nar/article/49/D1/D420/5983626) | [وب‌سایت](https://web.iitm.ac.in/bioinfo2/prothermdb)
15. ✅ **ThermoMutDB** — Xavier JS, et al. *ThermoMutDB: a thermodynamic database for missense mutations.* NAR 2021. [PMC7778973](https://pmc.ncbi.nlm.nih.gov/articles/PMC7778973) | [سایت + REST API](https://biosig.lab.uq.edu.au/thermomutdb) | **ThermoMutDB 2.0** — Rodrigues GD, et al. NAR 2026. [مقاله](https://academic.oup.com/nar/advance-article/doi/10.1093/nar/gkag1116/9026632)
16. ✅ **S669** — Pancotti C, et al. *Predicting protein stability changes upon single-point mutation: a thorough comparison of the available tools on a new dataset.* Bioinformatics 2022. DOI: [10.1093/bib/bbab555](https://doi.org/10.1093/bib/bbab555) | [PMC8921618](https://pmc.ncbi.nlm.nih.gov/articles/PMC8921618) | داده: [Zenodo record 7568094](https://zenodo.org/records/7568094) (669 واریانت؛ نگاشت UniProt در DDGemb)
17. ✅ **SSYM / P53 / Myoglobin** — [protddg-bench.github.io](https://protddg-bench.github.io)
18. ✅ **ProteinGym** — Notin P, et al. *ProteinGym: Large-Scale Benchmarks for Protein Design and Fitness Prediction.* NeurIPS 2023 (Datasets & Benchmarks). [سایت](https://proteingym.org) | [مقاله](https://proceedings.neurips.cc/paper_files/paper/2023/file/cac723e5ff29f65e3fcbb0739ae91bee-Paper-Datasets_and_Benchmarks.pdf)

## 3) روش‌ها: عدم‌قطعیت، selective prediction، ارزیابی تصمیم‌محور

19. ✅ **Greenman KP, Amini AP, Yang KK.** *Benchmarking uncertainty quantification for protein engineering.* bioRxiv 2023. DOI: [10.1101/2023.04.17.536962](https://www.biorxiv.org/content/10.1101/2023.04.17.536962v1) (نسخه چاپی: PLOS Computational Biology — ◑ تکمیل DOI در مرحله ۱)
20. ✅ **Ding W, Lu C, Li Y, Gong H, Wang Z.** *Decision benchmarking reveals when protein foundation models add experimental value.* bioRxiv 2026. [10.64898/2026.10.13.758966](https://www.biorxiv.org/content/10.64898/2026.10.13.758966v1)
21. ✅/◑ **TALK: One-Shot Batch Design for Protein Variant Effect Prediction.** arXiv [2611.11141](https://arxiv.org/abs/2611.11141) (عنوان و شناسه تأیید شد؛ چکیده کامل در مرحله ۱ خوانده و تکمیل می‌شود)
22. ✅ **Fannjiang C, et al.** *Conformal prediction under feedback covariate shift for biomolecular design.* PNAS 2022. DOI: [10.1073/pnas.2204569119](https://doi.org/10.1073/pnas.2204569119)
23. ✅ **Ding K, et al.** *Leveraging conformal prediction to annotate enzyme function space with limited false positives.* PLOS Computational Biology 2024. [مقاله](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1012135)
24. ✅ **PLUG** — *A Leakage-Free, Multifunctional Benchmark for Protein Function Prediction.* 2026. [لینک](https://thestacks.org/publications/plug-benchmark)
25. ◑ **Lakshminarayanan B, et al.** *Simple and scalable predictive uncertainty estimation using deep ensembles.* NeurIPS 2017.
26. ◑ **Gal Y, Ghahramani Z.** *Dropout as a Bayesian approximation for representing model uncertainty.* ICML 2016.
27. ◑ **Geifman Y, El-Yaniv R.** *Selective classification for deep neural networks.* NeurIPS 2017؛ و **SelectiveNet** (Geifman et al., NeurIPS 2019).
28. ◑ **Guo C, et al.** *On calibration of modern neural networks.* ICML 2017.

## 4) متفرقه

29. ✅ مخزن رسمی ProteinMPNN/ESM برای نصب: [github.com/facebookresearch/esm](https://github.com/facebookresearch/esm)
30. ✅ نسخه‌های وب ThermoMPNN/SPURS/ThermoMPNN-D (fallback، نه روش اصلی reproducibility): [Tamarind Bio](https://www.tamarind.bio/tools/thermompnn) | [NeuroSnap](https://neurosnap.ai/how-to-use/ThermoMPNN)

---

**قاعده نگهداشت:** هر منبع جدید، فقط پس از باز کردن مستقیم صفحه و تأیید وجود، با یکی از دو وضعیت ✅/◑ ثبت می‌شود. منابع ◑ پیش از استناد در FINAL_REPORT باید به ✅ تبدیل شوند. مقاله ساختگی = تخلف از قانون صداقت (Agent.md §3).
