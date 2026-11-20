# Literature exports

Put every exported file in `literature/exports/` (this folder is tracked by git; keep files under about 10 MB).

Naming: `YYYYMMDD_<source>_<queryID>.<ext>` with source in `scopus`, `ieee`, `leapspace`, `other`.
Examples: `20261119_scopus_S2.csv`, `20261119_scopus_S2.ris`, `20261119_ieee_I3.csv`, `20261119_leapspace_L1.ris`, `20261119_leapspace_L1_summary.md`.

Query set and claim map: `QUERIES.md`. Do not edit the exports by hand; if a query is changed, save the new one under a new date and
note the change in `exports/LOG.md` (date, query ID, exact string used, number of hits).

Screening plan once the exports are in: merge and de-duplicate by DOI and title, then screen titles and abstracts against these criteria
(include: PINN or PINN-like model, inverse or parameter-inference problem, any uncertainty, calibration, ensemble, conformal or sensor-placement
element, 2018 to 2026; exclude: forward-only solvers without uncertainty, non-physics ML), and tabulate for each claim C1 to C7 the closest prior work
and what it lacks. Output: `literature/NOVELTY_TABLE.md`.
