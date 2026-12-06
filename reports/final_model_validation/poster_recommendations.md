# Poster recommendations (poster session Dec 9)

**Aim:** one honest headline, three supporting panels, and one limitations box. All figures named below are in `figures/` as PNG (200 dpi) and PDF (vector). For the poster, use the PDFs.

## Headline (top banner)

> **A 4.5× smaller sequential recommender matches its teacher; distillation gives a small gain that the test data do not yet confirm.**

Sub-line: MovieLens 1M, hourly next-session prediction over 3,469 movies; 954 test users; 3 final seeds.

Avoid the headline "Distillation improves accuracy by 2.9%" unless it carries the interval: **+2.9% [−0.8%, +6.8%]**.

## Key numbers

| Number | Use as | Source |
|---|---|---|
| 688,056 → 154,040 parameters (−77.6%) | Main efficiency number | Table 3 |
| Estimated MACs 15.2 M → 3.7 M (−76%); median T4 latency 2.90 → 2.68 / 2.74 ms (−6 to −8%) | Show both: size falls far more than latency | `final_test_metrics_summary.csv` |
| Test NDCG@10: popularity 0.077, teacher 0.125, ordinary 0.126, distilled 0.129 | Main accuracy panel | Fig 1 |
| Distilled − ordinary: +0.0037 NDCG (+2.9%), 95% CI [−0.0010, +0.0085] | The honest primary result | Fig 2 |
| Neural models vs popularity: +62–68% NDCG, all CIs far from zero | The clearly supported result | `paired_test_differences.csv` |
| Less-popular targets: under 1% retrieved by every model; KD does not change this | Popularity-bias finding | Fig 5 |
| KD lists are more teacher-like (overlap 0.57 → 0.75) and narrower (288 → 185 distinct movies) | Mechanism-level observation | Fig 5, Table 2 |
| 45% of test users get no hit from any model in any seed | Context for what "small gain" means | Fig 6, `case_studies.md` |

## Recommended figures, in order

1. **`fig2_paired_test_differences`: the central figure.** It shows the primary comparison with both interval types and the three seed differences, plus the two secondary comparisons. Caption: "Paired test differences on 954 users. Only Distilled − Ordinary NDCG@10 is the primary comparison. Intervals that include zero do not show equivalence."
2. **`fig7_accuracy_vs_cost`.** Accuracy against parameters, MACs and latency in three small panels with one shared y-axis. It makes the "size ≠ speed" point without a dual axis.
3. **`fig5_popularity_groups`.** Head vs less-popular NDCG, less-popular share of recommendations, and catalog coverage. If space is short, keep panels 2 and 4.
4. **`fig1_final_test_performance`.** Simple bars with seed dots. Use it if a "results at a glance" panel is needed; otherwise Fig 2 already shows the means.
5. **Optional `fig6_case_studies`.** A compact table of rule-selected users, showing that individual outcomes vary in both directions. Present cases A-2 and B-2 side by side: the distilled student follows the teacher's recent-release list, which helps one user and hurts the other.
6. **Optional `fig3_per_seed_test_performance`** for the "consistency across seeds" question (KD highest NDCG in every seed; Recall order flips in seed 9).

**Do not reuse** the earlier `ranking_summary.png` from the evaluation export. It places NDCG, Recall and less-popular recall on one axis, which hides the less-popular values.

## Method panel (keep short)

- Chronological split by UTC hour; positives are ratings ≥ 4; all previously rated movies are excluded from ranking.
- Teacher SASRec (128 × 2 blocks) and student (32 × 1 block); five added feature groups selected per model on validation.
- KD loss: α·CE + (1 − α)·T²·KL(teacher ‖ student), with α = 0.5, T = 1; shared candidate masks; frozen teacher.
- Selection on validation only; configurations locked; test evaluated once on final seeds 7–9.
- Statistics: paired bootstrap over users (10,000 resamples), with seed-averaged and two-stage (seeds + users) variants.

## Limitations box (required for honesty)

- Three final seeds; intervals mostly reflect which users were sampled, not retraining variability.
- The KD α/T choice rested on one seed. Tuning budgets differed between roles.
- Context features shift between periods: 14% of test history positions use a recency value never seen in training.
- One dataset and one split; returning users only.

## Wording to avoid on the poster

| Avoid | Use instead |
|---|---|
| "KD improves accuracy" | "KD's mean accuracy is 2.9% higher; the paired 95% CI includes zero" |
| "KD outperforms the teacher" | "Distilled student's mean is slightly above the teacher's (not robust to seed variation)" |
| "Context features are most important" | "Removing context hurt validation NDCG most (single seed)" |
| "KD reduces popularity bias" or "KD worsens popularity bias" | "Less-popular retrieval stays below 1% for all models; KD's lists are narrower" |
| "78% faster" | "78% fewer parameters; latency 6–8% lower on a T4" |
