# Final per-user and case-study analysis (test split)

**Data.** 954 test users; final checkpoints for seeds 7, 8 and 9; the popularity baseline.

**Selection rules.** These are the earlier per-user analysis rules, now part of the repository as `src/evaluation/case_studies.py` and unchanged. They were fixed before any test result was inspected:
- Users are grouped on **seed-averaged** NDCG@10, so one lucky seed cannot make a case.
- A "substantial" difference is |Δ| ≥ 0.10, and its direction must hold in a majority of the three seeds.
- Within each scenario, the user at the median position and the most extreme user are shown (ties broken by user ID).
- Scenario C uses the user closest to the group's median target size and history length.
- Scenario E uses the user closest to the overall median Distilled − Ordinary difference.

**What was added.** Scenario C*, where all three neural models fail in every seed, picked with C's representative rule. Also added for each case: non-sensitive descriptors of the context features and popularity descriptors.

**Privacy.**
- The cases are pseudonymised: no MovieLens user IDs, timestamps, or age, occupation, gender or ZIP values.
- History is limited to the five most recent input titles.
- The table with user IDs is kept outside Git.

**Full lists.** Complete top-10 lists, target ranks and per-seed values for every case are in `tables/case_studies_test.md` (and `.csv`). The group evidence for all qualifying users is in `tables/per_user_test_stats/case_scenario_evidence.csv` and `tables/case_scenario_context.csv`.

## 1. How many users fall in each scenario?

| Scenario (rule) | Qualifying users | Share |
|---|---:|---:|
| A. Distillation helps (Distilled − Ordinary ≥ 0.10, majority of seeds) | 66 | 6.9% |
| B. Distillation hurts (Ordinary − Distilled ≥ 0.10, majority) | 32 | 3.4% |
| C. Both students fail (no hit in any seed) | 447 | 46.9% |
| C*. All three neural models fail (no hit in any seed) | 432 | 45.3% |
| D1. Teacher beats both students by ≥ 0.10 (majority) | 24 | 2.5% |
| D2. Ordinary beats teacher by ≥ 0.10 (majority) | 66 | 6.9% |
| D3. Distilled beats teacher by ≥ 0.10 (majority) | 46 | 4.8% |

Observations:

1. **Failure is the dominant outcome.** For 45% of test users, no neural model retrieves any target in any seed. These users have more less-popular targets than average (51% vs 37% of their targets). In the slightly larger group C (both students fail), the teacher's mean seed-averaged NDCG is only 0.0018. Anything said about distillation concerns the other ~55% of users.
2. **More users are substantially helped than hurt (66 vs 32).** Substantial changes are rare, though (10% of users), and the mean effect is small and statistically uncertain (`statistical_analysis.md` §2). Many more users change by smaller amounts: at the seed-averaged level, 25.3% are better and 25.5% worse.
3. **Benefit is only partly a stable property of the user.** Per-user Distilled − Ordinary differences correlate only 0.14–0.39 between seeds. 60 users gain in all three seeds and 41 lose in all three; most users' outcomes flip between retrainings. The case lists below are one seed's lists. The per-seed NDCG columns show how much each case depends on retraining.

## 2. Representative cases

All values are NDCG@10, shown as the seed-averaged value and the three per-seed values (7, 8, 9).

### A. Distillation helps

- **A-1:**
  - **User:** 169 earlier positives. Target hour of 3 recent releases: Erin Brockovich, Small Time Crooks, Almost Famous (all 2000), one of them less popular.
  - **Scores:** teacher 0.54 (0.67, 0.50, 0.44); ordinary 0.26 (0.18, 0.18, 0.40); distilled 0.42 (0.37, 0.40, 0.48).
  - **What happens:** in seed 7 the distilled student hits 2/3 targets at ranks 4 and 6, the ordinary student 1/3 at rank 5. The distilled list shares 8 of 10 titles with the teacher's list.
  - **Consistency:** distillation is better in 3/3 seeds.
- **A-2:**
  - **User:** one target, Almost Famous (2000).
  - **Scores:** teacher 0.48; ordinary 0.47 (0.39, 0.39, 0.63); distilled 0.83 (1.0, 1.0, 0.5).
  - **What happens:** the distilled student ranks the target first in two seeds.
  - **Consistency:** better in 2 of 3 seeds, worse in seed 9.

In both A cases the targets are year-2000 releases that the teacher also ranks highly. This is *consistent with* the student picking up the teacher's ranking of recent releases. It does not show that teacher transfer caused the gain.

### B. Distillation hurts

- **B-2:**
  - **User:** recent inputs are older classics and a few late-1990s films. Target: Annie Hall (1977).
  - **Scores:** the ordinary student ranks it in the top 10 in all three seeds (1.0, 0.29, 0.63). The distilled student never does (rank 13 in the shown seed), and neither does the teacher (rank 23).
  - **What happens:** the ordinary list (The Godfather, Annie Hall, Citizen Kane, Chinatown, …) follows the classic-film pattern of the history. The distilled list instead resembles the teacher's list of 2000 releases (Gladiator, High Fidelity, Erin Brockovich, X-Men, …).
- **B-1:**
  - **User:** 14 targets, mostly classic adventure films. Target hour: Raiders of the Lost Ark, The African Queen, Lawrence of Arabia, The Princess Bride, …
  - **Scores:** the ordinary student hits Raiders in all three seeds (0.14, 0.29, 0.09). The distilled student and the teacher score 0 in every seed. Popularity scores 0.17.

The B cases mirror the A cases. When the teacher's preference for recent releases does not fit a user, a student that follows the teacher more closely does worse. This again is a hypothesis consistent with the evidence:
- **List overlap:** distilled–teacher top-10 overlap is 0.75 vs 0.57 for the ordinary student.
- **Group evidence:** in group B, the teacher's seed-averaged NDCG is 0.15 against the ordinary student's 0.34.

### C / C*. All models fail

- **C-1:**
  - **User:** targets are two less-popular 2000 releases (popularity ranks around 1,850).
  - **Results:** every model places them at ranks of roughly 700–2,150. All three neural lists consist of head movies and largely coincide with the popularity list.
- **C-2:**
  - **User:** two head targets (Office Space, Election).
  - **Results:** the teacher and distilled student reach ranks 12–14 for Election but not the top 10.

Many users in this group receive near-identical, popularity-like lists from all models. Explaining these failures would need retrieval diagnostics beyond top-10 metrics, such as target-rank distributions; a first summary is in `tables/per_user_test_stats/case_scenario_evidence.csv`.

### D1. Teacher beats both students (24 users)

- **D1-2:**
  - **User:** targets include Star Wars: Episode IV (1977).
  - **Scores:** teacher 0.78; ordinary 0.32; distilled 0.49. The popularity baseline scores 0.88 at the shown seed.
- **D1-1:**
  - **User:** 35 targets.
  - **Scores:** the teacher (0.35) is beaten at the shown seed by the popularity baseline.

The users the teacher helps most are often ones whose targets are very popular titles.

### D2 / D3. Students beat the teacher

- **D3-1:**
  - **User:** two head targets including High Fidelity (2000).
  - **Scores:** distilled 0.55 (0.58, 0.83, 0.24); teacher 0.39; ordinary 0.30.
- **D2:** The 66 D2 users show that, for a sizeable minority, the ordinary student's lists suit the user better than the teacher's.
- **Overlap:** distilled–teacher overlap is similar in the D2 group (0.73) and the A group (0.71), so overlap alone does not separate these groups.

### E. Median user

- **E-1:**
  - **User:** 27 targets, 8 less popular.
  - **Scores:** all models score near zero (teacher 0.04, students 0.02). The single hit moves between seeds.
- **E-2:** also near zero.

The typical user sees essentially no difference between the students, in line with the 49% ties.

## 3. Observed patterns and possible explanations

**Observed (measured on all users, not only the shown cases):**
- **Distillation moves the student toward the teacher.**
  - Teacher top-10 overlap rises from 0.575 to 0.748 (the report's figure, reproduced).
  - Less-popular items take a smaller share of recommended slots: 6.3% vs 7.2% (paired difference −0.0085, 95% CI [−0.0122, −0.0049]).
  - Catalog coverage per seed falls: 185 vs 288 distinct movies; the teacher recommends 190.
- **The gain is in popular (head) targets.** Distilled − Ordinary head NDCG +0.0080, 95% CI [+0.0016, +0.0145]. Less-popular NDCG −0.0003, CI [−0.0021, +0.0016].
- **Exploratory cohorts:** the Distilled − Ordinary NDCG difference is positive for users with long histories (> 100 positives; +0.0088, CI [+0.0024, +0.0153], 491 users). It is near zero for medium and short histories. This is one of 12 cohort cells, tested without correction, so treat it as hypothesis-generating only (`per_user_test_stats/stats_cohorts.csv`).
- **Context descriptors do not separate the groups.** Five-star share, multi-movie-hour share and the recency of the last input are similar across scenarios A, B and C (`tables/case_scenario_context.csv`). For 84% of test users, the most recent input is 30 or more days before the target hour; for 12.7% it is a year or more (see `final_validation_report.md` §3.2).

**Possible explanations (not tested):**
- Teacher supervision may act as a pull toward the teacher's recent-release, head-heavy ranking. This would help users whose targets match it (A) and hurt users with idiosyncratic, older-film tastes (B).
- Lower catalog coverage would be expected under such a pull.
- Testing these explanations needs controlled experiments, such as varying α at fixed seeds, or comparing KD against a teacher with a different popularity profile. Neither was run (no new training in this task).

**What the cases do not show:** the cases cannot attribute a user's outcome to any specific added feature. Integrated Gradients describes score contributions relative to a reference input, and the feature-removal screening was run once (seed 0) on validation. Neither is a controlled test of a feature's effect on test accuracy.
