REVISED COURSE REPORT -- LATEX SOURCE

Upload the source ZIP to Overleaf and select main.tex as the main document.
Compiler: pdfLaTeX. Bibliography: BibTeX (Overleaf runs it automatically).

main.tex             Main report (6 body pages + 1 references page).
supplementary.tex    Separate supplementary material (2 pages).
references.bib       Bibliography, based on the supplied proposal and verified sources.
neurips_2026.sty     Unmodified style file from the supplied template.
figures/             Learning curves from the completed evaluation export.
ig_table.tex         Attribution table included by supplementary.tex.
test_seeds.tex       Per-seed table included by supplementary.tex.

Local compilation from this folder:
  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  pdflatex main.tex
  pdflatex supplementary.tex
  pdflatex supplementary.tex

The supplied proposal and original draft are unchanged. This package is outside
of the Git repository. No training or test evaluation was rerun.

The report uses the completed notebooks and evaluation export shared in this
conversation. Statistical intervals are validation-only. Checkpoint sizes are
labeled MiB because the implementation divides bytes by 1024 squared. Latencies
are means of per-seed statistics; training times cover final training batches.
Earlier weighting experiments are not added to this supplement because their
full supporting artifacts were not part of the current evaluation export.

Review the report's author list and AI-assistance statement before submission.
The conference checklist is not included: the course request specifies a
six-page report and separate supplement, and the proposal did not include it.
