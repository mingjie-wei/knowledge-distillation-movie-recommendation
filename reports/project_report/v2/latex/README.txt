REVISED COURSE REPORT -- LATEX SOURCE (v2)

v2 adds the final independent validation (reports/final_model_validation/) to the
v1 report. v1 is unchanged in ../../v1/. See ../CHANGELOG.md for every change.

Upload the source ZIP to Overleaf and select main.tex as the main document.
Compiler: pdfLaTeX. Bibliography: BibTeX (Overleaf runs it automatically).

main.tex             Main report (6 body pages + 1 references page).
supplementary.tex    Separate supplementary material (5 pages in v2).
references.bib       Bibliography, based on the supplied proposal and verified sources.
neurips_2026.sty     Unmodified style file from the supplied template.
figures/             Learning curves from the completed evaluation export.
ig_table.tex         Attribution table included by supplementary.tex.
test_seeds.tex       Per-seed table included by supplementary.tex.
test_paired.tex, popularity_paired.tex, context_shift.tex
                     v2 supplementary tables, generated from
                     reports/final_model_validation/tables/ by
                     python -m experiments.final_validation.report_v2_tables

Local compilation from this folder:
  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  pdflatex main.tex
  pdflatex supplementary.tex
  bibtex supplementary
  pdflatex supplementary.tex
  pdflatex supplementary.tex

v2 also needs the placeins package (supplementary.tex). In Overleaf, set
main.tex as the main document for the report and recompile with
supplementary.tex as the main document for the supplement.

The supplied proposal and original draft are unchanged. No training or test
evaluation was rerun for v1 or v2.

The v1 text used the completed notebooks and evaluation export. Its statistical
intervals were validation-only; v2 adds paired test intervals from the final
validation. Checkpoint sizes are labeled MiB because the implementation divides
bytes by 1024 squared. Latencies
are means of per-seed statistics; training times cover final training batches.
Earlier weighting experiments are not added to this supplement because their
full supporting artifacts were not part of the current evaluation export.

Review the report's author list and AI-assistance statement before submission.
The conference checklist is not included: the course request specifies a
six-page report and separate supplement, and the proposal did not include it.
