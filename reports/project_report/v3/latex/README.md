# Revised ECE 661 report and supplementary material

## Files

- `main.tex`: main report, six body pages and one reference page in the supplied PDF.
- `supplementary.tex`: supplementary material, ten pages in the supplied PDF.
- `neurips_2026.sty`: the project's original paper style.
- `figures/learning_curves.png`: the existing repository learning-curve export used by the report.
- `REVISION_NOTES.md`: a summary of editorial changes, factual corrections, and evidence sources.

The separately supplied `main_revised.txt` and `supplementary_revised.txt` contain the same LaTeX source as the corresponding `.tex` files.

This package includes the follow-up typographic polish: the main-report code URL fits on one line, Section 5.5 uses periods consistently in its bold lead-ins, and the supplementary repository path breaks at a directory slash. All twenty-five table captions were checked and already appeared above their tables, including Table S10. Page counts remain unchanged.

## Compile in Overleaf

1. Upload the contents of this source ZIP as an Overleaf project.
2. Set the compiler to **XeLaTeX**.
3. Select `main.tex` as the main document to compile the report, or `supplementary.tex` to compile the supplement.
4. Recompile as needed to resolve cross-references. Bibliographies are included in the source; no BibTeX step or external `.bib` file is required.

The delivered PDFs were compiled with Tectonic's XeTeX engine. The source also uses standard LaTeX packages. A different TeX installation or font version may cause small differences in line or page breaks.

## Compile locally with Tectonic

From this directory:

```sh
tectonic main.tex
tectonic supplementary.tex
```

## Evidence and scope

This revision was checked against the uploaded drafts, the course project guidelines, and the committed code and result artifacts at repository revision:

`a68ec5e41802c8c5ddb2f84a277d762ea9b8fd00`

Repository: <https://github.com/mingjie-wei/knowledge-distillation-movie-recommendation>

The work revised presentation and checked reported values against saved artifacts. It did not retrain models, rerun the experiment, or modify the remote repository. The learning-curve figure is the existing export, not a newly reconstructed plot.
