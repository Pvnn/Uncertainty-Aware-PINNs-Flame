# Export log

Exports were saved on 19 Nov 2026 with the short file names below (S1.ris ... L7.docx), not the dated names in README.md. Hit counts are the number of records parsed from each file (Scopus RIS: one per TY tag; IEEE CSV: one per row); I did not check them against the count shown in each database interface, and the Scopus/IEEE date-range and document-type filters were not recorded at export time. Query strings: see QUERIES.md (the exact string is copied below for the database queries).

| date | source | query ID | exact string used | records parsed | file |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-11-19 | Scopus | S1 | TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND (flame* OR combustion OR "premixed" OR "reacting flow*") AND (uncertaint* OR "confidence interval*" OR "credible interval*" OR calibrat* OR conformal OR ensemble* OR bayesian)) | 70 | S1.ris |
| 2026-11-19 | Scopus | S2 | TITLE-ABS-KEY(("physics-informed" W/3 (neural OR network*) OR "PINN*") AND conformal*) | 43 | S2.ris |
| 2026-11-19 | Scopus | S3 | TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND ensemble* AND ("warm start*" OR "warm-start*" OR "transfer learning" OR "fine-tun*" OR "pre-train*" OR "meta-learning") AND (uncertaint* OR calibrat*)) | 27 | S3.ris |
| 2026-11-19 | Scopus | S4 | TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND ("inverse problem*" OR "parameter inference" OR "parameter estimation" OR "parameter identification") AND (coverage OR "PICP" OR "reliability diagram*" OR "expected calibration error" OR "empirical coverage" OR "prediction interval*")) | 49 | S4.ris |
| 2026-11-19 | Scopus | S5 | TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND ("sensor placement" OR "sensor location*" OR "optimal experimental design" OR "active learning" OR "next measurement") AND (uncertaint* OR variance)) | 90 | S5.ris |
| 2026-11-19 | Scopus | S6 | TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND ("forward-mode" OR "forward mode" OR "taylor-mode" OR "L-BFGS" OR "second-order optimi*" OR "hybrid optimi*" OR "collocation point*") AND (flame* OR combustion OR "reacting flow*" OR "chemical kinetic*" OR stiff)) | 18 | S6.ris |
| 2026-11-19 | Scopus | S7 | TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND (counterflow OR "counter-flow" OR "pressure curvature" OR "flame speed" OR "activation energy") AND (identifiab* OR "ill-posed*" OR sensitivity OR bias)) | 90 | S7.ris |
| 2026-11-19 | IEEE Xplore | I1 | ("All Metadata":"physics-informed" OR "All Metadata":"PINN") AND ("All Metadata":flame OR "All Metadata":combustion OR "All Metadata":premixed) AND ("All Metadata":uncertainty OR "All Metadata":calibrat* OR "All Metadata":conformal OR "All Metadata":ensemble) | 10 | I1.csv |
| 2026-11-19 | IEEE Xplore | I2 | ("All Metadata":"physics-informed") AND ("All Metadata":"conformal prediction") | 17 | I2.csv |
| 2026-11-19 | IEEE Xplore | I3 | ("All Metadata":"physics-informed") AND ("All Metadata":ensemble) AND ("All Metadata":"warm start" OR "All Metadata":"transfer learning" OR "All Metadata":"fine-tuning" OR "All Metadata":"meta-learning") AND ("All Metadata":uncertainty) | 6 | I3.csv |
| 2026-11-19 | IEEE Xplore | I4 | ("All Metadata":"physics-informed") AND ("All Metadata":"inverse problem" OR "All Metadata":"parameter estimation") AND ("All Metadata":coverage OR "All Metadata":"prediction interval" OR "All Metadata":calibration) | 17 | I4.csv |
| 2026-11-19 | IEEE Xplore | I5 | ("All Metadata":"physics-informed") AND ("All Metadata":"sensor placement" OR "All Metadata":"optimal experimental design" OR "All Metadata":"active learning") AND ("All Metadata":uncertainty) | 8 | I5.csv |
| 2026-11-19 | IEEE Xplore | I6 | ("All Metadata":"physics-informed") AND ("All Metadata":"L-BFGS" OR "All Metadata":"forward-mode" OR "All Metadata":"automatic differentiation") AND ("All Metadata":"training cost" OR "All Metadata":speedup OR "All Metadata":efficient) | 62 | I6.csv |
| 2026-11-19 | Leapspace | L1 | prompt in QUERIES.md | n/a (report) | L1.docx |
| 2026-11-19 | Leapspace | L2 | prompt in QUERIES.md | n/a (report) | L2.docx |
| 2026-11-19 | Leapspace | L3 | prompt in QUERIES.md | n/a (report) | L3.docx |
| 2026-11-19 | Leapspace | L4 | prompt in QUERIES.md | n/a (report) | L4.docx |
| 2026-11-19 | Leapspace | L5 | prompt in QUERIES.md | n/a (report) | L5.docx |
| 2026-11-19 | Leapspace | L6 | prompt in QUERIES.md | n/a (report) | L6.docx |
| 2026-11-19 | Leapspace | L7 | prompt in QUERIES.md | n/a (report) | L7.docx |
