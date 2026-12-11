# Suggested revisions to the v1 report (for team review)

These are proposals only. `main.tex`, `supplementary.tex` and the PDFs were **not** edited. Each block gives the location, the current text, and LaTeX ready to paste in. Finding IDs (C1, M1–M7, m1–m13) refer to [`report_review.md`](report_review.md). All numbers come from `tables/` in this folder.

---

## 1. Abstract (C1, M2, M3)

**Current (last three sentences):**
> Across three final training seeds, the distilled student achieves test NDCG@10 of $0.1295\pm0.0028$ and Recall@10 of $0.1460\pm0.0029$, relative improvements of 2.9\% and 4.2\% over the ordinary student. It also exceeds the teacher's mean accuracy while using approximately 78\% fewer parameters. Single-query GPU latency improves only modestly. Popularity-stratified evaluation shows improved head-item metrics but slightly lower less-popular retrieval than the ordinary student. Distillation improves overall accuracy in this setting without resolving sparse retrieval of less-popular movies.

**Proposed:**
```latex
Across three final training seeds, the distilled student achieves test NDCG@10 of $0.1295\pm0.0028$ and Recall@10 of $0.1460\pm0.0029$, 2.9\% and 4.2\% higher than the ordinary student and higher in NDCG for all three seeds. Paired bootstrap intervals over the 954 test users nevertheless include zero (NDCG: $-0.8\%$ to $+6.8\%$), so the test data are consistent with a modest benefit but do not establish one. The distilled student's mean accuracy is also slightly above the teacher's while using approximately 78\% fewer parameters; single-query GPU latency improves only modestly. The distilled student's gain is concentrated in popular movies: less-popular retrieval remains below 1\% of target occurrences for all models and is not improved by distillation, which also narrows the range of recommended movies.
```

---

## 2. Experimental setup, second and third paragraphs (M6, M7)

**Current:**
> The teacher selects learning rate 0.0003, dropout 0.2, and zero weight decay. The ordinary student selects 0.0005, 0.2, and 0.001, respectively. KD fixes those student settings and searches six combinations … Thus, KD confirmation checks that selection rather than comparing multiple KD finalists.

**Proposed (replace, then add one sentence):**
```latex
The teacher selects learning rate 0.0003, dropout 0.2, and zero weight decay. The ordinary student selects 0.0005, 0.2, and 0.001, respectively; these are its baseline settings, which a separate 51-run Optuna TPE study of the ID-only student had chosen beforehand (20 configurations on seeds 0 and 4, the top three and the previous default confirmed on seeds 5--6). For the teacher, no tuned setting beat the baseline on seed 0; for the student, the best seed-0 tuning result lost to the baseline on the confirmation seeds. KD fixes the student's settings and searches six combinations of $\alpha\in\{0.3,0.5,0.7\}$ and $T\in\{1,2\}$ on seed 0; only the best combination is rerun on seeds 1--2. The top three seed-0 KD results differ by less than 0.001 NDCG, below seed-to-seed variation, so the specific $\alpha$ and $T$ are weakly determined. Including screening, the teacher, ordinary student, and KD student used 28, 23, and 11 training runs respectively. Because KD inherits the student's configuration, our comparison measures the effect of adding teacher supervision to that configuration rather than each method at its own optimum.
```

---

## 3. §5.1, second paragraph and a new table (C1, M1, m1, m10)

**Current:**
> KD increases mean teacher overlap from 57.5\% to 74.8\%. Recall SD decreases from 0.0071 to 0.0029 across the three seeds. On validation, … These analyses reuse the selection split and are exploratory. Paired test confidence intervals were not computed, so test improvements are descriptive rather than claims of statistical significance.

Also in the first paragraph:
> The teacher's mean performance need not exceed the student's for its supervision to be useful in this experiment.

**Proposed:**
```latex
KD increases mean teacher overlap from 57.5\% to 74.8\%. Table~\ref{tab:paired} reports paired test differences on the same 954 users. For the primary comparison, distilled minus ordinary NDCG@10, the user-clustered 95\% bootstrap interval is $[-0.0010, 0.0085]$ and a paired randomization test gives $p=0.13$; the corresponding Recall@10 interval also includes zero. Users are evenly split: 25\% have higher seed-averaged NDCG with KD, 25\% lower, and 49\% are tied, mostly because neither model retrieves a target. Intervals that also resample training seeds are wider, and three seeds give little information about retraining variability. The distilled-minus-teacher difference excludes zero only when seeds are not resampled and no multiple-comparison adjustment is applied. On validation, KD achieves mean NDCG 0.1525 and Recall 0.1735, versus 0.1437 and 0.1560 for the ordinary student; this larger difference is measured on the split used for selection and is exploratory.
```
Replace the "need not exceed" sentence with:
```latex
A teacher need not outperform the student for distillation to help; whether it helped here is uncertain (Table~\ref{tab:paired}).
```

**New Table T1** (place after Table 2):
```latex
\begin{table}[ht]
\caption{Paired test differences (first model minus second) on 954 users, seeds 7--9. Intervals are 95\% percentile bootstrap intervals (10,000 resamples). \emph{Users}: resample users after averaging each user's three seeds. \emph{Seeds+users}: two-stage resampling. Only the first NDCG row is the primary comparison.}
\label{tab:paired}\centering\small
\begin{tabular}{@{}llrrcc@{}}\toprule
Comparison & Metric & Diff. & Rel. & 95\% CI (users) & 95\% CI (seeds+users)\\\midrule
Distilled $-$ ordinary & NDCG@10 & $+0.0037$ & $+2.9\%$ & $[-0.0010, +0.0085]$ & $[-0.0026, +0.0097]$\\
 & Recall@10 & $+0.0059$ & $+4.2\%$ & $[-0.0020, +0.0139]$ & $[-0.0062, +0.0194]$\\
Distilled $-$ teacher & NDCG@10 & $+0.0049$ & $+3.9\%$ & $[+0.0011, +0.0087]$ & $[-0.0002, +0.0101]$\\
 & Recall@10 & $+0.0074$ & $+5.4\%$ & $[+0.0017, +0.0135]$ & $[-0.0002, +0.0157]$\\
Ordinary $-$ teacher & NDCG@10 & $+0.0012$ & $+1.0\%$ & $[-0.0044, +0.0069]$ & $[-0.0053, +0.0076]$\\
 & Recall@10 & $+0.0015$ & $+1.1\%$ & $[-0.0072, +0.0103]$ & $[-0.0099, +0.0131]$\\
Distilled $-$ popularity & NDCG@10 & $+0.0526$ & $+68\%$ & $[+0.0380, +0.0673]$ & $[+0.0376, +0.0676]$\\\bottomrule
\end{tabular}
\end{table}
```

If space is short, keep the first two rows and the popularity row, and move the rest to the supplement. Figure `figures/fig2_paired_test_differences.pdf` is an alternative to the table.

---

## 4. §5.2 Efficiency, one added sentence (m3)

After "Estimated MACs decrease from 15.21 million to 3.71 million.":
```latex
Most of the student's estimate (3.1 million) comes from projecting genre, year, and title features for every catalog movie at each query; these projections do not depend on the user and could be precomputed in deployment.
```

---

## 5. §5.3, first and third paragraphs (M4, M5, m2, m4)

**Current (first paragraph):**
> …and then declines sharply while training loss continues decreasing. … These observations are consistent with a regularizing effect of teacher supervision, but architecture, features, and optimizer settings also differ between teacher and student.

**Proposed:**
```latex
…and then declines sharply while training loss continues decreasing. Because validation follows training in time, this gap may reflect overfitting, temporal distribution shift, or both; our splits cannot separate them. KD's milder decline is consistent with, but does not demonstrate, a regularizing effect of teacher supervision; architecture, features, and optimizer settings also differ between teacher and student.
```

**Current (third paragraph, after the screening numbers):**
> These are fixed-setting, single-seed comparisons, not evidence that a feature is universally necessary or harmful.

**Add:**
```latex
Apart from context removal and the teacher's content removal, single-group removals change NDCG by less than typical seed-to-seed variation. The context features also shift between periods: the most recent input precedes the target hour by under a day in 66\% of training examples but by 30 days or more in 84\% of test queries, and 14\% of test history positions fall in a recency bucket ($\geq$365 days) that never occurs in training. Context removal was evaluated on validation only, so its benefit for later periods is not established.
```

**IG sentence (m2).** Current: "mean absolute history-content attribution is 4.17 for the ordinary student and 2.89 for KD; mean signed title-candidate contribution is 1.02 and 1.46, respectively." Append:
```latex
Score scales differ between models, so these values describe each model separately rather than ranking the models.
```

---

## 6. §5.4, first paragraph (M3)

**Current:**
> Table~\ref{tab:pop} shows that KD improves head-group NDCG and macro Recall relative to the ordinary student, while slightly reducing less-popular metrics.

**Proposed:**
```latex
Table~\ref{tab:pop} shows that the distilled student's gain over the ordinary student is concentrated in popular targets: head NDCG increases by 0.008 (paired 95\% CI $[0.002, 0.015]$), whereas less-popular NDCG differs by $-0.0003$ ($[-0.002, 0.002]$), which is statistically indistinguishable from zero. Distillation also shifts recommendations toward the teacher's: less-popular movies fill 6.3\% of the distilled student's top-10 slots versus 7.2\% for the ordinary student ($[-1.2, -0.5]$ percentage points), and the distilled student recommends 185 distinct movies per seed versus 288. These shifts are consistent with the popularity bias in teacher supervision that motivates stratified distillation,\citep{chen2022} although we did not test that mechanism.
```

---

## 7. Limitations, last paragraph of §5.4 (M4, M6)

**Append:**
```latex
Hyperparameter budgets differed between roles, and KD's $\alpha$ and $T$ were selected on a single seed. The interaction-context features follow different distributions in training, validation, and test. Only three final seeds were trained, so paired intervals capture user sampling much better than retraining variability.
```

---

## 8. Conclusion, first sentence (C1)

**Current:**
> Knowledge distillation improves the compact student's mean test NDCG@10 by 2.9\% and Recall@10 by 4.2\% without increasing its parameter count.

**Proposed:**
```latex
Knowledge distillation raised the compact student's mean test NDCG@10 by 2.9\% and Recall@10 by 4.2\% without increasing its parameter count, but paired intervals include zero, so a benefit is suggested rather than established.
```

Also replace "Less-popular retrieval remains weak and does not improve over the ordinary student." with:
```latex
Less-popular retrieval remains weak, is not improved by distillation, and the distilled student's lists cover fewer distinct movies.
```

---

## 9. Supplement §1 and §3 (M7)

- **§1:** after "student settings are 0.0005, 0.2, and 0.001", add: "(chosen by an earlier 51-run Optuna TPE study of the ID-only student; see the repository's `reports/ordinary_student_hpo.md`)".
- **§3:** retitle it "Validation and test uncertainty". Add Table T1, or a version with per-seed rows from `tables/paired_test_differences.csv`. Replace "They do not establish test significance." with "Test intervals are given in Table X of the main report."

---

## 10. Contributions paragraph (M7; roles must be confirmed by the team)

Add before the AI-assistance paragraph:
```latex
\paragraph{Contributions.} F.~Memari built the data pipeline and its verification, audited the ordinary student, ran the 51-run hyperparameter study that set the student's baseline training settings, implemented the per-user paired bootstrap and case-study analyses, and performed the final statistical validation. M.~Wei engineered the added features, restructured the training and tuning pipeline, tuned and trained the teacher, ordinary student, and distilled student, ran the final evaluation and Integrated Gradients analysis, and drafted the report. Y.~Wang [role to be completed by the team].
```

---

## 11. References (m7, m8)

Replace `chen2022`:
```bibtex
@inproceedings{chen2022,
  title = {Unbiased Knowledge Distillation for Recommendation},
  author = {Chen, Gang and Chen, Jiawei and Feng, Fuli and Zhou, Sheng and He, Xiangnan},
  booktitle = {Proceedings of the Sixteenth ACM International Conference on Web Search and Data Mining (WSDM)},
  pages = {976--984},
  year = {2023},
  doi = {10.1145/3539597.3570477},
  url = {https://arxiv.org/abs/2211.14729}
}
```
Add, and cite in §4 where Optuna/TPE and the bootstrap are introduced:
```bibtex
@inproceedings{akiba2019,
  title = {Optuna: A Next-generation Hyperparameter Optimization Framework},
  author = {Akiba, Takuya and Sano, Shotaro and Yanase, Toshihiko and Ohta, Takeru and Koyama, Masanori},
  booktitle = {ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  year = {2019}, doi = {10.1145/3292500.3330701}, url = {https://arxiv.org/abs/1907.10902}
}
@inproceedings{bergstra2011,
  title = {Algorithms for Hyper-Parameter Optimization},
  author = {Bergstra, James and Bardenet, R{\'e}mi and Bengio, Yoshua and K{\'e}gl, Bal{\'a}zs},
  booktitle = {Advances in Neural Information Processing Systems 24},
  year = {2011}
}
@book{efron1993,
  title = {An Introduction to the Bootstrap},
  author = {Efron, Bradley and Tibshirani, Robert J.},
  publisher = {Chapman \& Hall},
  year = {1993}
}
```

---

## 12. AI-assistance statement (m9)

The team should list every AI assistant used for any part of the submitted work, including the data pipeline, the validation, HPO and statistical analyses, and the report. Wording is left to the team.

---

## Space budget

The report is 6 body pages. The largest additions are Table T1 (about 9 lines) and four or five sentences. To make room:
- Move Table 3 (efficiency) or the per-seed discussion to the supplement.
- Shorten the efficiency paragraph on training-time attribution.
