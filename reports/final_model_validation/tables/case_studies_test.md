# Test-set case studies (generated, pseudonymised)

Selection rules: `src/evaluation/case_studies.py` CRITERIA (seed-averaged NDCG@10, τ = 0.10, direction in a majority of the three seeds; the median-position and the most extreme qualifying user are shown). C* uses the representative-user rule of C. User IDs, timestamps and profile values are omitted; history shows the five most recent input titles. ✓ marks a target.

## A. Distillation helps (Distilled ≫ Ordinary) — 66 qualifying users

### Case A-1 (lists from seed 7)

- History: 169 earlier positives (50 used). Five most recent inputs (oldest first): Election (1999) | Scream (1996) | Sixth Sense, The (1999) | Big (1988) | Heart and Souls (1993)
- Input context: 50% five-star; 98% in multi-movie hours; most recent input 30 – 365 days before the target hour.
- Target hour: 3 movies, 1 less popular (median popularity rank 248): Erin Brockovich (2000) | Small Time Crooks (2000) | Almost Famous (2000)
- Seeds (of 3) where Distilled > Ordinary: 3; Ordinary > Distilled: 0; Teacher > both: 2

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.671, 0.498, 0.437] | 0.671 / 0.667 | [1, 346, 4] | 1.00 | ✓ Erin Brockovich (2000); High Fidelity (2000); Gladiator (2000); ✓ Almost Famous (2000); Patriot, The (2000); Fight Club (1999); Meet the Parents (2000); Silence of the Lambs, The (1991); Usual Suspects, The (1995); U-571 (2000) |
| Ordinary | [0.182, 0.182, 0.402] | 0.182 / 0.333 | [5, 201, 11] | 0.80 | Meet the Parents (2000); Patriot, The (2000); Gladiator (2000); High Fidelity (2000); ✓ Erin Brockovich (2000); American Pie (1999); Any Given Sunday (1999); Frequency (2000); U-571 (2000); Remember the Titans (2000) |
| Distilled | [0.369, 0.402, 0.478] | 0.369 / 0.667 | [4, 185, 6] | 0.90 | Gladiator (2000); Patriot, The (2000); Meet the Parents (2000); ✓ Erin Brockovich (2000); High Fidelity (2000); ✓ Almost Famous (2000); Fight Club (1999); U-571 (2000); Any Given Sunday (1999); American Pie (1999) |
| Popularity | deterministic | 0.000 / 0.000 | [61, 862, 152] | 1.00 | Silence of the Lambs, The (1991); Schindler's List (1993); Godfather, The (1972); Forrest Gump (1994); Groundhog Day (1993); Fugitive, The (1993); Usual Suspects, The (1995); Ghostbusters (1984); Blade Runner (1982); One Flew Over the Cuckoo's Nest (1975) |

### Case A-2 (lists from seed 7)

- History: 235 earlier positives (50 used). Five most recent inputs (oldest first): Limey, The (1999) | Time Bandits (1981) | Sleepy Hollow (1999) | Eraserhead (1977) | Mad Max 2 (a.k.a. The Road Warrior) (1981)
- Input context: 66% five-star; 100% in multi-movie hours; most recent input 30 – 365 days before the target hour.
- Target hour: 1 movies, 0 less popular (median popularity rank 248): Almost Famous (2000)
- Seeds (of 3) where Distilled > Ordinary: 2; Ordinary > Distilled: 1; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.631, 0.387, 0.431] | 0.631 / 1.000 | [2] | 1.00 | Erin Brockovich (2000); ✓ Almost Famous (2000); Chicken Run (2000); Meet the Parents (2000); Gladiator (2000); X-Men (2000); Sixth Sense, The (1999); Talented Mr. Ripley, The (1999); Patriot, The (2000); Cider House Rules, The (1999) |
| Ordinary | [0.387, 0.387, 0.631] | 0.387 / 1.000 | [5] | 1.00 | X-Men (2000); Gladiator (2000); Meet the Parents (2000); Chicken Run (2000); ✓ Almost Famous (2000); Erin Brockovich (2000); Patriot, The (2000); Mission: Impossible 2 (2000); Sixth Sense, The (1999); Braveheart (1995) |
| Distilled | [1.0, 1.0, 0.5] | 1.000 / 1.000 | [1] | 1.00 | ✓ Almost Famous (2000); Gladiator (2000); X-Men (2000); Chicken Run (2000); Erin Brockovich (2000); Meet the Parents (2000); Patriot, The (2000); Sixth Sense, The (1999); Cider House Rules, The (1999); Talented Mr. Ripley, The (1999) |
| Popularity | deterministic | 0.000 / 0.000 | [117] | 1.00 | Raiders of the Lost Ark (1981); Sixth Sense, The (1999); Braveheart (1995); Back to the Future (1985); Shakespeare in Love (1998); Jurassic Park (1993); E.T. the Extra-Terrestrial (1982); Ghostbusters (1984); Casablanca (1942); Aliens (1986) |

## B. Distillation hurts (Ordinary ≫ Distilled) — 32 qualifying users

### Case B-1 (lists from seed 7)

- History: 88 earlier positives (50 used). Five most recent inputs (oldest first): Close Encounters of the Third Kind (1977) | Ladyhawke (1985) | Bachelor Party (1984) | Predator (1987) | Hidden, The (1987)
- Input context: 28% five-star; 100% in multi-movie hours; most recent input 30 – 365 days before the target hour.
- Target hour: 14 movies, 2 less popular (median popularity rank 348): Adventures of Robin Hood, The (1938) | African Queen, The (1951) | Princess Bride, The (1987) | Raiders of the Lost Ark (1981) | Lawrence of Arabia (1962) | Treasure of the Sierra Madre, The (1948) (+8 more)
- Seeds (of 3) where Distilled > Ordinary: 0; Ordinary > Distilled: 3; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [963, 256, 27, 25, 137, 696, 58, 725, 1377, 694, 169, 2027, 523, 541] | 1.00 | American Beauty (1999); Being John Malkovich (1999); Gladiator (2000); X-Men (2000); Erin Brockovich (2000); High Fidelity (2000); Patriot, The (2000); Fargo (1996); Meet the Parents (2000); Sixth Sense, The (1999) |
| Ordinary | [0.139, 0.293, 0.085] | 0.139 / 0.071 | [280, 107, 17, 2, 39, 275, 21, 443, 1546, 164, 96, 1253, 420, 597] | 1.00 | X-Men (2000); ✓ Raiders of the Lost Ark (1981); American Beauty (1999); Gladiator (2000); Braveheart (1995); Monty Python and the Holy Grail (1974); Jaws (1975); Sixth Sense, The (1999); Chicken Run (2000); Saving Private Ryan (1998) |
| Distilled | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [392, 132, 38, 11, 43, 259, 41, 475, 1675, 271, 121, 1496, 460, 604] | 1.00 | X-Men (2000); American Beauty (1999); Gladiator (2000); Patriot, The (2000); Sixth Sense, The (1999); Chicken Run (2000); Being John Malkovich (1999); Braveheart (1995); High Fidelity (2000); Fargo (1996) |
| Popularity | deterministic | 0.174 / 0.143 | [473, 72, 10, 3, 121, 355, 27, 569, 1340, 287, 216, 1458, 450, 279] | 1.00 | American Beauty (1999); Saving Private Ryan (1998); ✓ Raiders of the Lost Ark (1981); Silence of the Lambs, The (1991); Sixth Sense, The (1999); Fargo (1996); Schindler's List (1993); Shawshank Redemption, The (1994); Braveheart (1995); ✓ Princess Bride, The (1987) |

### Case B-2 (lists from seed 9)

- History: 53 earlier positives (50 used). Five most recent inputs (oldest first): Mariachi, El (1992) | Almost Famous (2000) | NeverEnding Story, The (1984) | Star Wars: Episode IV - A New Hope (1977) | American Beauty (1999)
- Input context: 50% five-star; 96% in multi-movie hours; most recent input ≥ 365 days before the target hour.
- Target hour: 1 movies, 0 less popular (median popularity rank 66): Annie Hall (1977)
- Seeds (of 3) where Distilled > Ordinary: 0; Ordinary > Distilled: 3; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [23] | 1.00 | Gladiator (2000); High Fidelity (2000); X-Men (2000); Erin Brockovich (2000); Usual Suspects, The (1995); Shawshank Redemption, The (1994); L.A. Confidential (1997); Chicken Run (2000); Shakespeare in Love (1998); Toy Story (1995) |
| Ordinary | [1.0, 0.289, 0.631] | 0.631 / 1.000 | [2] | 1.00 | Godfather, The (1972); ✓ Annie Hall (1977); L.A. Confidential (1997); One Flew Over the Cuckoo's Nest (1975); Blade Runner (1982); Citizen Kane (1941); Shakespeare in Love (1998); Godfather: Part II, The (1974); Maltese Falcon, The (1941); Chinatown (1974) |
| Distilled | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [13] | 1.00 | High Fidelity (2000); Gladiator (2000); Erin Brockovich (2000); Chicken Run (2000); X-Men (2000); Usual Suspects, The (1995); Shawshank Redemption, The (1994); L.A. Confidential (1997); Shakespeare in Love (1998); Meet the Parents (2000) |
| Popularity | deterministic | 0.000 / 0.000 | [30] | 1.00 | Shawshank Redemption, The (1994); Godfather, The (1972); L.A. Confidential (1997); Shakespeare in Love (1998); Jurassic Park (1993); Terminator, The (1984); Toy Story (1995); Men in Black (1997); Groundhog Day (1993); Fugitive, The (1993) |

## C. Both students fail (no hit in any seed) — 447 qualifying users

### Case C-1 (lists from seed 7)

- History: 111 earlier positives (50 used). Five most recent inputs (oldest first): Three Days of the Condor (1975) | Who Framed Roger Rabbit? (1988) | Stand and Deliver (1987) | Modern Times (1936) | Close Encounters of the Third Kind (1977)
- Input context: 32% five-star; 98% in multi-movie hours; most recent input ≥ 365 days before the target hour.
- Target hour: 2 movies, 2 less popular (median popularity rank 1850): I'm the One That I Want (2000) | Dancer in the Dark (2000)
- Seeds (of 3) where Distilled > Ordinary: 0; Ordinary > Distilled: 0; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [1970, 741] | 1.00 | American Beauty (1999); Raiders of the Lost Ark (1981); Shawshank Redemption, The (1994); Back to the Future (1985); Being John Malkovich (1999); Princess Bride, The (1987); L.A. Confidential (1997); Forrest Gump (1994); Alien (1979); Hunt for Red October, The (1990) |
| Ordinary | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [1558, 706] | 1.00 | Being John Malkovich (1999); American Beauty (1999); Raiders of the Lost Ark (1981); Princess Bride, The (1987); Back to the Future (1985); Christmas Story, A (1983); Shawshank Redemption, The (1994); L.A. Confidential (1997); Ferris Bueller's Day Off (1986); Babe (1995) |
| Distilled | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [2037, 1013] | 1.00 | Raiders of the Lost Ark (1981); American Beauty (1999); Shawshank Redemption, The (1994); Back to the Future (1985); L.A. Confidential (1997); Forrest Gump (1994); Princess Bride, The (1987); Alien (1979); Terminator, The (1984); Being John Malkovich (1999) |
| Popularity | deterministic | 0.000 / 0.000 | [2153, 1151] | 1.00 | American Beauty (1999); Raiders of the Lost Ark (1981); Shawshank Redemption, The (1994); Princess Bride, The (1987); Back to the Future (1985); L.A. Confidential (1997); Being John Malkovich (1999); Terminator, The (1984); Alien (1979); Forrest Gump (1994) |

### Case C-2 (lists from seed 7)

- History: 114 earlier positives (50 used). Five most recent inputs (oldest first): Atlantic City (1980) | Run Lola Run (Lola rennt) (1998) | Limey, The (1999) | Ghost Dog: The Way of the Samurai (1999) | Dog Day Afternoon (1975)
- Input context: 32% five-star; 100% in multi-movie hours; most recent input 30 – 365 days before the target hour.
- Target hour: 2 movies, 0 less popular (median popularity rank 170): Office Space (1999) | Election (1999)
- Seeds (of 3) where Distilled > Ordinary: 0; Ordinary > Distilled: 0; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [237, 12] | 1.00 | High Fidelity (2000); American Beauty (1999); Being John Malkovich (1999); Erin Brockovich (2000); Magnolia (1999); Chicken Run (2000); Almost Famous (2000); Fight Club (1999); Talented Mr. Ripley, The (1999); Gladiator (2000) |
| Ordinary | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [183, 33] | 1.00 | American Beauty (1999); Being John Malkovich (1999); High Fidelity (2000); Gladiator (2000); Fight Club (1999); Terminator 2: Judgment Day (1991); Matrix, The (1999); Magnolia (1999); Almost Famous (2000); Erin Brockovich (2000) |
| Distilled | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [235, 14] | 1.00 | American Beauty (1999); High Fidelity (2000); Being John Malkovich (1999); Almost Famous (2000); Gladiator (2000); Magnolia (1999); Erin Brockovich (2000); Chicken Run (2000); Fight Club (1999); Annie Hall (1977) |
| Popularity | deterministic | 0.000 / 0.000 | [219, 39] | 1.00 | American Beauty (1999); Saving Private Ryan (1998); Raiders of the Lost Ark (1981); Matrix, The (1999); Terminator 2: Judgment Day (1991); Schindler's List (1993); Shawshank Redemption, The (1994); Braveheart (1995); Princess Bride, The (1987); Back to the Future (1985) |

## C*. All three neural models fail (no hit in any seed) — 432 qualifying users

### Case C*-1 (lists from seed 7)

- History: 111 earlier positives (50 used). Five most recent inputs (oldest first): Three Days of the Condor (1975) | Who Framed Roger Rabbit? (1988) | Stand and Deliver (1987) | Modern Times (1936) | Close Encounters of the Third Kind (1977)
- Input context: 32% five-star; 98% in multi-movie hours; most recent input ≥ 365 days before the target hour.
- Target hour: 2 movies, 2 less popular (median popularity rank 1850): I'm the One That I Want (2000) | Dancer in the Dark (2000)
- Seeds (of 3) where Distilled > Ordinary: 0; Ordinary > Distilled: 0; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [1970, 741] | 1.00 | American Beauty (1999); Raiders of the Lost Ark (1981); Shawshank Redemption, The (1994); Back to the Future (1985); Being John Malkovich (1999); Princess Bride, The (1987); L.A. Confidential (1997); Forrest Gump (1994); Alien (1979); Hunt for Red October, The (1990) |
| Ordinary | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [1558, 706] | 1.00 | Being John Malkovich (1999); American Beauty (1999); Raiders of the Lost Ark (1981); Princess Bride, The (1987); Back to the Future (1985); Christmas Story, A (1983); Shawshank Redemption, The (1994); L.A. Confidential (1997); Ferris Bueller's Day Off (1986); Babe (1995) |
| Distilled | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [2037, 1013] | 1.00 | Raiders of the Lost Ark (1981); American Beauty (1999); Shawshank Redemption, The (1994); Back to the Future (1985); L.A. Confidential (1997); Forrest Gump (1994); Princess Bride, The (1987); Alien (1979); Terminator, The (1984); Being John Malkovich (1999) |
| Popularity | deterministic | 0.000 / 0.000 | [2153, 1151] | 1.00 | American Beauty (1999); Raiders of the Lost Ark (1981); Shawshank Redemption, The (1994); Princess Bride, The (1987); Back to the Future (1985); L.A. Confidential (1997); Being John Malkovich (1999); Terminator, The (1984); Alien (1979); Forrest Gump (1994) |

### Case C*-2 (lists from seed 7)

- History: 114 earlier positives (50 used). Five most recent inputs (oldest first): Atlantic City (1980) | Run Lola Run (Lola rennt) (1998) | Limey, The (1999) | Ghost Dog: The Way of the Samurai (1999) | Dog Day Afternoon (1975)
- Input context: 32% five-star; 100% in multi-movie hours; most recent input 30 – 365 days before the target hour.
- Target hour: 2 movies, 0 less popular (median popularity rank 170): Office Space (1999) | Election (1999)
- Seeds (of 3) where Distilled > Ordinary: 0; Ordinary > Distilled: 0; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [237, 12] | 1.00 | High Fidelity (2000); American Beauty (1999); Being John Malkovich (1999); Erin Brockovich (2000); Magnolia (1999); Chicken Run (2000); Almost Famous (2000); Fight Club (1999); Talented Mr. Ripley, The (1999); Gladiator (2000) |
| Ordinary | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [183, 33] | 1.00 | American Beauty (1999); Being John Malkovich (1999); High Fidelity (2000); Gladiator (2000); Fight Club (1999); Terminator 2: Judgment Day (1991); Matrix, The (1999); Magnolia (1999); Almost Famous (2000); Erin Brockovich (2000) |
| Distilled | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [235, 14] | 1.00 | American Beauty (1999); High Fidelity (2000); Being John Malkovich (1999); Almost Famous (2000); Gladiator (2000); Magnolia (1999); Erin Brockovich (2000); Chicken Run (2000); Fight Club (1999); Annie Hall (1977) |
| Popularity | deterministic | 0.000 / 0.000 | [219, 39] | 1.00 | American Beauty (1999); Saving Private Ryan (1998); Raiders of the Lost Ark (1981); Matrix, The (1999); Terminator 2: Judgment Day (1991); Schindler's List (1993); Shawshank Redemption, The (1994); Braveheart (1995); Princess Bride, The (1987); Back to the Future (1985) |

## D1. Teacher beats both students — 24 qualifying users

### Case D1-1 (lists from seed 7)

- History: 50 earlier positives (50 used). Five most recent inputs (oldest first): Cell, The (2000) | Nurse Betty (2000) | Almost Famous (2000) | Meet the Parents (2000) | Any Given Sunday (1999)
- Input context: 44% five-star; 98% in multi-movie hours; most recent input ≥ 365 days before the target hour.
- Target hour: 35 movies, 4 less popular (median popularity rank 125): Heat (1995) | Twelve Monkeys (1995) | Seven (Se7en) (1995) | Mallrats (1995) | Pulp Fiction (1994) | Forrest Gump (1994) (+29 more)
- Seeds (of 3) where Distilled > Ordinary: 2; Ordinary > Distilled: 1; Teacher > both: 2

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.502, 0.085, 0.464] | 0.502 / 0.143 | [145, 68, 32, 297, 7, 10, 111, 14, 79, 239, 11, 187, 9, 1148, 41, 369, 74, 435, 21, 1045, 56, 84, 267, 6, 82, 167, 43, 33, 1, 58, 40, 697, 192, 113, 67] | 1.00 | ✓ Sixth Sense, The (1999); Erin Brockovich (2000); Being John Malkovich (1999); Fargo (1996); Shawshank Redemption, The (1994); ✓ Saving Private Ryan (1998); ✓ Pulp Fiction (1994); Schindler's List (1993); ✓ Star Wars: Episode VI - Return of the Jedi (1983); ✓ Forrest Gump (1994) |
| Ordinary | [0.139, 0.404, 0.095] | 0.139 / 0.029 | [142, 69, 40, 154, 16, 30, 93, 18, 64, 187, 53, 317, 99, 1108, 144, 906, 128, 372, 39, 709, 81, 67, 282, 15, 62, 105, 47, 139, 2, 222, 19, 330, 299, 728, 82] | 0.70 | Mission: Impossible 2 (2000); ✓ Sixth Sense, The (1999); Green Mile, The (1999); Erin Brockovich (2000); Frequency (2000); Hurricane, The (1999); Pitch Black (2000); Remember the Titans (2000); Space Cowboys (2000); Shanghai Noon (2000) |
| Distilled | [0.284, 0.139, 0.246] | 0.284 / 0.057 | [134, 79, 36, 220, 10, 21, 157, 22, 76, 271, 23, 240, 28, 1075, 74, 496, 109, 370, 20, 849, 65, 100, 277, 12, 69, 113, 33, 44, 1, 59, 26, 562, 231, 312, 35] | 1.00 | ✓ Sixth Sense, The (1999); Erin Brockovich (2000); Mission: Impossible 2 (2000); Green Mile, The (1999); Being John Malkovich (1999); Cider House Rules, The (1999); Shawshank Redemption, The (1994); Shanghai Noon (2000); Fargo (1996); ✓ Pulp Fiction (1994) |
| Popularity | deterministic | 0.539 / 0.114 | [160, 53, 102, 663, 13, 18, 111, 21, 68, 363, 1, 148, 4, 1723, 11, 69, 183, 518, 40, 1269, 63, 73, 239, 2, 246, 365, 147, 103, 5, 39, 170, 1049, 121, 104, 497] | 1.00 | ✓ Star Wars: Episode V - The Empire Strikes Back (1980); ✓ Saving Private Ryan (1998); Raiders of the Lost Ark (1981); ✓ Star Wars: Episode VI - Return of the Jedi (1983); ✓ Sixth Sense, The (1999); Fargo (1996); Schindler's List (1993); Shawshank Redemption, The (1994); Godfather, The (1972); Princess Bride, The (1987) |

### Case D1-2 (lists from seed 8)

- History: 57 earlier positives (50 used). Five most recent inputs (oldest first): Happiness (1998) | Bug's Life, A (1998) | Lock, Stock & Two Smoking Barrels (1998) | Matrix, The (1999) | Sixth Sense, The (1999)
- Input context: 44% five-star; 100% in multi-movie hours; most recent input ≥ 365 days before the target hour.
- Target hour: 2 movies, 0 less popular (median popularity rank 8): Star Wars: Episode IV - A New Hope (1977) | Shawshank Redemption, The (1994)
- Seeds (of 3) where Distilled > Ordinary: 2; Ordinary > Distilled: 0; Teacher > both: 3

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.5, 0.832, 1.0] | 0.832 / 1.000 | [1, 6] | 1.00 | ✓ Star Wars: Episode IV - A New Hope (1977); Gladiator (2000); Shakespeare in Love (1998); Godfather, The (1972); Star Wars: Episode V - The Empire Strikes Back (1980); ✓ Shawshank Redemption, The (1994); Toy Story (1995); Blade Runner (1982); Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963); Wizard of Oz, The (1939) |
| Ordinary | [0.387, 0.264, 0.307] | 0.264 / 0.500 | [17, 4] | 1.00 | Gladiator (2000); Magnolia (1999); Erin Brockovich (2000); ✓ Shawshank Redemption, The (1994); Almost Famous (2000); Cider House Rules, The (1999); Talented Mr. Ripley, The (1999); Chicken Run (2000); Shakespeare in Love (1998); Election (1999) |
| Distilled | [0.387, 0.398, 0.693] | 0.398 / 1.000 | [8, 7] | 1.00 | Gladiator (2000); Magnolia (1999); Chicken Run (2000); Erin Brockovich (2000); Almost Famous (2000); Shakespeare in Love (1998); ✓ Shawshank Redemption, The (1994); ✓ Star Wars: Episode IV - A New Hope (1977); Election (1999); Godfather, The (1972) |
| Popularity | deterministic | 0.877 / 1.000 | [1, 4] | 1.00 | ✓ Star Wars: Episode IV - A New Hope (1977); Star Wars: Episode V - The Empire Strikes Back (1980); Raiders of the Lost Ark (1981); ✓ Shawshank Redemption, The (1994); Godfather, The (1972); Princess Bride, The (1987); Back to the Future (1985); Shakespeare in Love (1998); Jurassic Park (1993); Terminator, The (1984) |

## D2. Ordinary Student beats Teacher — 66 qualifying users

### Case D2-1 (lists from seed 9)

- History: 157 earlier positives (50 used). Five most recent inputs (oldest first): Shaft's Big Score! (1972) | Godfather, The (1972) | Sting, The (1973) | Bean (1997) | Dog Day Afternoon (1975)
- Input context: 18% five-star; 100% in multi-movie hours; most recent input 30 – 365 days before the target hour.
- Target hour: 3 movies, 0 less popular (median popularity rank 343): Poseidon Adventure, The (1972) | Arachnophobia (1990) | Patriot, The (2000)
- Seeds (of 3) where Distilled > Ordinary: 1; Ordinary > Distilled: 2; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [915, 278, 12] | 0.90 | High Fidelity (2000); Erin Brockovich (2000); Gladiator (2000); Being John Malkovich (1999); X-Men (2000); Fight Club (1999); Meet the Parents (2000); Magnolia (1999); Chicken Run (2000); Cell, The (2000) |
| Ordinary | [0.156, 0.167, 0.148] | 0.148 / 0.333 | [930, 283, 8] | 0.90 | Gladiator (2000); X-Men (2000); High Fidelity (2000); Erin Brockovich (2000); Almost Famous (2000); Fight Club (1999); Meet the Parents (2000); ✓ Patriot, The (2000); Cell, The (2000); Chicken Run (2000) |
| Distilled | [0.235, 0.0, 0.0] | 0.000 / 0.000 | [847, 270, 13] | 1.00 | Gladiator (2000); X-Men (2000); Erin Brockovich (2000); High Fidelity (2000); Chicken Run (2000); Being John Malkovich (1999); Almost Famous (2000); Meet the Parents (2000); Magnolia (1999); Fight Club (1999) |
| Popularity | deterministic | 0.000 / 0.000 | [349, 215, 88] | 1.00 | Star Wars: Episode IV - A New Hope (1977); Star Wars: Episode VI - Return of the Jedi (1983); Princess Bride, The (1987); Being John Malkovich (1999); Terminator, The (1984); Toy Story (1995); Men in Black (1997); Alien (1979); Groundhog Day (1993); Fugitive, The (1993) |

### Case D2-2 (lists from seed 9)

- History: 53 earlier positives (50 used). Five most recent inputs (oldest first): Mariachi, El (1992) | Almost Famous (2000) | NeverEnding Story, The (1984) | Star Wars: Episode IV - A New Hope (1977) | American Beauty (1999)
- Input context: 50% five-star; 96% in multi-movie hours; most recent input ≥ 365 days before the target hour.
- Target hour: 1 movies, 0 less popular (median popularity rank 66): Annie Hall (1977)
- Seeds (of 3) where Distilled > Ordinary: 0; Ordinary > Distilled: 3; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [23] | 1.00 | Gladiator (2000); High Fidelity (2000); X-Men (2000); Erin Brockovich (2000); Usual Suspects, The (1995); Shawshank Redemption, The (1994); L.A. Confidential (1997); Chicken Run (2000); Shakespeare in Love (1998); Toy Story (1995) |
| Ordinary | [1.0, 0.289, 0.631] | 0.631 / 1.000 | [2] | 1.00 | Godfather, The (1972); ✓ Annie Hall (1977); L.A. Confidential (1997); One Flew Over the Cuckoo's Nest (1975); Blade Runner (1982); Citizen Kane (1941); Shakespeare in Love (1998); Godfather: Part II, The (1974); Maltese Falcon, The (1941); Chinatown (1974) |
| Distilled | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [13] | 1.00 | High Fidelity (2000); Gladiator (2000); Erin Brockovich (2000); Chicken Run (2000); X-Men (2000); Usual Suspects, The (1995); Shawshank Redemption, The (1994); L.A. Confidential (1997); Shakespeare in Love (1998); Meet the Parents (2000) |
| Popularity | deterministic | 0.000 / 0.000 | [30] | 1.00 | Shawshank Redemption, The (1994); Godfather, The (1972); L.A. Confidential (1997); Shakespeare in Love (1998); Jurassic Park (1993); Terminator, The (1984); Toy Story (1995); Men in Black (1997); Groundhog Day (1993); Fugitive, The (1993) |

## D3. Distilled Student beats Teacher — 46 qualifying users

### Case D3-1 (lists from seed 7)

- History: 126 earlier positives (50 used). Five most recent inputs (oldest first): Paper Chase, The (1973) | Fight Club (1999) | Ice Storm, The (1997) | Sleepy Hollow (1999) | Blowup (1966)
- Input context: 12% five-star; 96% in multi-movie hours; most recent input ≥ 365 days before the target hour.
- Target hour: 2 movies, 0 less popular (median popularity rank 128): High Fidelity (2000) | Chicken Run (2000)
- Seeds (of 3) where Distilled > Ordinary: 2; Ordinary > Distilled: 0; Teacher > both: 1

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.92, 0.264, 0.0] | 0.920 / 1.000 | [1, 3] | 1.00 | ✓ High Fidelity (2000); Godfather, The (1972); ✓ Chicken Run (2000); Magnolia (1999); Graduate, The (1967); Maltese Falcon, The (1941); Casablanca (1942); Manhattan (1979); Annie Hall (1977); Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963) |
| Ordinary | [0.387, 0.264, 0.237] | 0.387 / 0.500 | [2, 31] | 0.90 | Erin Brockovich (2000); ✓ High Fidelity (2000); Magnolia (1999); Cider House Rules, The (1999); Annie Hall (1977); Schindler's List (1993); Boys Don't Cry (1999); All About My Mother (Todo Sobre Mi Madre) (1999); Insider, The (1999); Croupier (1998) |
| Distilled | [0.58, 0.832, 0.237] | 0.580 / 1.000 | [2, 8] | 1.00 | Godfather, The (1972); ✓ High Fidelity (2000); Magnolia (1999); Annie Hall (1977); Schindler's List (1993); Erin Brockovich (2000); Casablanca (1942); ✓ Chicken Run (2000); Shawshank Redemption, The (1994); Gladiator (2000) |
| Popularity | deterministic | 0.000 / 0.000 | [71, 105] | 1.00 | Star Wars: Episode V - The Empire Strikes Back (1980); Saving Private Ryan (1998); Raiders of the Lost Ark (1981); Terminator 2: Judgment Day (1991); Schindler's List (1993); Shawshank Redemption, The (1994); Braveheart (1995); Godfather, The (1972); Princess Bride, The (1987); Back to the Future (1985) |

### Case D3-2 (lists from seed 7)

- History: 235 earlier positives (50 used). Five most recent inputs (oldest first): Limey, The (1999) | Time Bandits (1981) | Sleepy Hollow (1999) | Eraserhead (1977) | Mad Max 2 (a.k.a. The Road Warrior) (1981)
- Input context: 66% five-star; 100% in multi-movie hours; most recent input 30 – 365 days before the target hour.
- Target hour: 1 movies, 0 less popular (median popularity rank 248): Almost Famous (2000)
- Seeds (of 3) where Distilled > Ordinary: 2; Ordinary > Distilled: 1; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.631, 0.387, 0.431] | 0.631 / 1.000 | [2] | 1.00 | Erin Brockovich (2000); ✓ Almost Famous (2000); Chicken Run (2000); Meet the Parents (2000); Gladiator (2000); X-Men (2000); Sixth Sense, The (1999); Talented Mr. Ripley, The (1999); Patriot, The (2000); Cider House Rules, The (1999) |
| Ordinary | [0.387, 0.387, 0.631] | 0.387 / 1.000 | [5] | 1.00 | X-Men (2000); Gladiator (2000); Meet the Parents (2000); Chicken Run (2000); ✓ Almost Famous (2000); Erin Brockovich (2000); Patriot, The (2000); Mission: Impossible 2 (2000); Sixth Sense, The (1999); Braveheart (1995) |
| Distilled | [1.0, 1.0, 0.5] | 1.000 / 1.000 | [1] | 1.00 | ✓ Almost Famous (2000); Gladiator (2000); X-Men (2000); Chicken Run (2000); Erin Brockovich (2000); Meet the Parents (2000); Patriot, The (2000); Sixth Sense, The (1999); Cider House Rules, The (1999); Talented Mr. Ripley, The (1999) |
| Popularity | deterministic | 0.000 / 0.000 | [117] | 1.00 | Raiders of the Lost Ark (1981); Sixth Sense, The (1999); Braveheart (1995); Back to the Future (1985); Shakespeare in Love (1998); Jurassic Park (1993); E.T. the Extra-Terrestrial (1982); Ghostbusters (1984); Casablanca (1942); Aliens (1986) |

## E. Typical user (median Distilled − Ordinary difference) — all 954 qualifying users

### Case E-1 (lists from seed 7)

- History: 84 earlier positives (50 used). Five most recent inputs (oldest first): Star Trek VI: The Undiscovered Country (1991) | Star Trek: The Wrath of Khan (1982) | There's Something About Mary (1998) | Wizard of Oz, The (1939) | Blues Brothers, The (1980)
- Input context: 42% five-star; 94% in multi-movie hours; most recent input 7 – 30 days before the target hour.
- Target hour: 27 movies, 8 less popular (median popularity rank 281): Taxi Driver (1976) | Schindler's List (1993) | Casablanca (1942) | Crying Game, The (1992) | Microcosmos (Microcosmos: Le peuple de l'herbe) (1996) | Perfect Candidate, A (1996) (+21 more)
- Seeds (of 3) where Distilled > Ordinary: 1; Ordinary > Distilled: 1; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.064, 0.069] | 0.000 / 0.000 | [109, 17, 40, 74, 750, 1953, 1087, 61, 86, 101, 436, 514, 25, 22, 367, 234, 263, 268, 1323, 901, 1556, 126, 231, 220, 240, 708, 985] | 1.00 | Almost Famous (2000); Magnolia (1999); Erin Brockovich (2000); Chicken Run (2000); Gladiator (2000); Talented Mr. Ripley, The (1999); Fight Club (1999); Sixth Sense, The (1999); Meet the Parents (2000); Best in Show (2000) |
| Ordinary | [0.0, 0.073, 0.0] | 0.000 / 0.000 | [80, 18, 37, 48, 399, 1208, 541, 21, 122, 286, 379, 242, 14, 28, 774, 101, 334, 355, 1106, 834, 1547, 180, 422, 187, 83, 325, 964] | 0.90 | Almost Famous (2000); Magnolia (1999); Erin Brockovich (2000); Best in Show (2000); Chicken Run (2000); All About My Mother (Todo Sobre Mi Madre) (1999); Boys Don't Cry (1999); American Movie (1999); Shakespeare in Love (1998); Meet the Parents (2000) |
| Distilled | [0.0, 0.0, 0.073] | 0.000 / 0.000 | [68, 12, 20, 45, 471, 1666, 684, 51, 60, 153, 330, 399, 25, 29, 219, 207, 229, 304, 1098, 819, 1184, 134, 158, 174, 252, 592, 890] | 1.00 | Almost Famous (2000); Magnolia (1999); Chicken Run (2000); Erin Brockovich (2000); Gladiator (2000); Shakespeare in Love (1998); Talented Mr. Ripley, The (1999); Fight Club (1999); North by Northwest (1959); Sixth Sense, The (1999) |
| Popularity | deterministic | 0.069 / 0.037 | [53, 8, 25, 102, 1303, 2300, 428, 12, 64, 63, 222, 537, 200, 58, 218, 308, 178, 507, 2933, 1079, 1332, 246, 137, 191, 645, 849, 1150] | 1.00 | Star Wars: Episode IV - A New Hope (1977); Saving Private Ryan (1998); Raiders of the Lost Ark (1981); Matrix, The (1999); Star Wars: Episode VI - Return of the Jedi (1983); Sixth Sense, The (1999); Terminator 2: Judgment Day (1991); ✓ Schindler's List (1993); Shawshank Redemption, The (1994); Braveheart (1995) |

### Case E-2 (lists from seed 8)

- History: 21 earlier positives (21 used). Five most recent inputs (oldest first): U Turn (1997) | Good Will Hunting (1997) | Palmetto (1998) | Out of Sight (1998) | Saving Private Ryan (1998)
- Input context: 33% five-star; 100% in multi-movie hours; most recent input ≥ 365 days before the target hour.
- Target hour: 8 movies, 3 less popular (median popularity rank 508): Casino (1995) | Safe (1995) | True Romance (1993) | Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963) | Raiders of the Lost Ark (1981) | Zero Effect (1998) (+2 more)
- Seeds (of 3) where Distilled > Ordinary: 1; Ordinary > Distilled: 1; Teacher > both: 0

| Model | NDCG@10 by seed (7, 8, 9) | NDCG@10 / Recall@10 (shown seed) | Target ranks | Head share of list | Top-10 |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 / 0.000 | [282, 1723, 239, 181, 12, 701, 2314, 769] | 1.00 | Braveheart (1995); Sixth Sense, The (1999); Star Wars: Episode V - The Empire Strikes Back (1980); Toy Story (1995); Star Wars: Episode IV - A New Hope (1977); Schindler's List (1993); Jurassic Park (1993); Terminator, The (1984); Men in Black (1997); Forrest Gump (1994) |
| Ordinary | [0.08, 0.0, 0.0] | 0.000 / 0.000 | [289, 1368, 282, 154, 18, 693, 1873, 306] | 1.00 | Gladiator (2000); Sixth Sense, The (1999); X-Men (2000); Braveheart (1995); Patriot, The (2000); Fight Club (1999); Fargo (1996); Erin Brockovich (2000); Being John Malkovich (1999); Schindler's List (1993) |
| Distilled | [0.0, 0.0, 0.08] | 0.000 / 0.000 | [334, 1653, 339, 128, 11, 861, 2186, 521] | 1.00 | Sixth Sense, The (1999); Gladiator (2000); Braveheart (1995); Star Wars: Episode IV - A New Hope (1977); Star Wars: Episode V - The Empire Strikes Back (1980); X-Men (2000); Patriot, The (2000); Being John Malkovich (1999); Jurassic Park (1993); Schindler's List (1993) |
| Popularity | deterministic | 0.126 / 0.125 | [355, 1686, 316, 39, 3, 826, 2073, 593] | 1.00 | Star Wars: Episode IV - A New Hope (1977); Star Wars: Episode V - The Empire Strikes Back (1980); ✓ Raiders of the Lost Ark (1981); Sixth Sense, The (1999); Fargo (1996); Schindler's List (1993); Braveheart (1995); Princess Bride, The (1987); Back to the Future (1985); Shakespeare in Love (1998) |

