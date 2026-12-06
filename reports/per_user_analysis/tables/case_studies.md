# Case studies (generated)

Selection rules: see `case_criteria.json` (τ = 0.1 seed-averaged NDCG@10; direction must hold in a majority of seeds). Counts are qualifying users.

### A. Distillation helps (Distilled ≫ Ordinary) — 8 qualifying users

#### Case A — user 3592 (lists shown for seed 1)
- History: 306 earlier positives (50 used as input); 340 movies rated before (all excluded). Most recent input: Patton (1970) | Killing Fields, The (1984) | Dune (1984) | Thin Red Line, The (1998) | Star Wars: Episode I - The Phantom Menace (1999) | Hard Day's Night, A (1964) | Teenage Mutant Ninja Turtles (1990) | Cabaret (1972) | Patriot, The (2000) | Steel Magnolias (1989)
- Target hour (2 movies, 0 less popular): High Fidelity (2000) | Best in Show (2000)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.3066, 0.0, 0.0] | 0.000 | 0/2 | 38 | Doctor Zhivago (1965); Fargo (1996); Maltese Falcon, The (1941); Amadeus (1984); Midnight Cowboy (1969); Vertigo (1958); Treasure of the Sierra Madre, The (1948); High Noon (1952); Mary Poppins (1964); Young Frankenstein (1974) |
| Ordinary Student | [0.0, 0.2641, 0.2372] | 0.264 | 1/2 | 4 | Fargo (1996); Erin Brockovich (2000); Midnight Cowboy (1969); **✓** High Fidelity (2000); L.A. Confidential (1997); Straight Story, The (1999); Run Lola Run (Lola rennt) (1998); Psycho (1960); Taxi Driver (1976); Amadeus (1984) |
| Distilled Student | [0.2044, 0.3869, 0.3066] | 0.387 | 1/2 | 2 | Fargo (1996); **✓** High Fidelity (2000); Erin Brockovich (2000); L.A. Confidential (1997); Blade Runner (1982); Raiders of the Lost Ark (1981); Usual Suspects, The (1995); Amadeus (1984); Shawshank Redemption, The (1994); Godfather: Part II, The (1974) |
| Popularity | — | 0.000 | 0/2 | 58 | Raiders of the Lost Ark (1981); Matrix, The (1999); Star Wars: Episode VI - Return of the Jedi (1983); Fargo (1996); Terminator 2: Judgment Day (1991); Shawshank Redemption, The (1994); L.A. Confidential (1997); Jurassic Park (1993); Terminator, The (1984); Alien (1979) |

#### Case A — user 2878 (lists shown for seed 0)
- History: 371 earlier positives (50 used as input); 649 movies rated before (all excluded). Most recent input: Bone Collector, The (1999) | Robin Hood: Men in Tights (1993) | Dear God (1996) | Dancing at Lughnasa (1998) | After Life (1998) | Sister Act 2: Back in the Habit (1993) | Spellbound (1945) | Remains of the Day, The (1993) | Mina Tannenbaum (1994) | Anywhere But Here (1999)
- Target hour (2 movies, 0 less popular): Being John Malkovich (1999) | Talented Mr. Ripley, The (1999)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 | 0/2 | 64 | Unforgiven (1992); Mansfield Park (1999); Cider House Rules, The (1999); Chicken Run (2000); League of Their Own, A (1992); Last of the Mohicans, The (1992); Perfect Storm, The (2000); Manhattan (1979); Harold and Maude (1971); X-Men (2000) |
| Ordinary Student | [0.2184, 0.1934, 0.5641] | 0.218 | 1/2 | 6 | Manhattan (1979); Maltese Falcon, The (1941); Perfect Storm, The (2000); Sleeper (1973); L.A. Confidential (1997); **✓** Being John Malkovich (1999); On the Waterfront (1954); Godfather: Part II, The (1974); Erin Brockovich (2000); Usual Suspects, The (1995) |
| Distilled Student | [0.7904, 0.8066, 0.3066] | 0.790 | 2/2 | 1 | **✓** Being John Malkovich (1999); Erin Brockovich (2000); Maltese Falcon, The (1941); L.A. Confidential (1997); Chicken Run (2000); American Beauty (1999); Usual Suspects, The (1995); Godfather: Part II, The (1974); Manhattan (1979); **✓** Talented Mr. Ripley, The (1999) |
| Popularity | — | 0.204 | 1/2 | 7 | American Beauty (1999); Saving Private Ryan (1998); Silence of the Lambs, The (1991); Schindler's List (1993); Shawshank Redemption, The (1994); L.A. Confidential (1997); **✓** Being John Malkovich (1999); Fugitive, The (1993); Usual Suspects, The (1995); Godfather: Part II, The (1974) |

### B. Distillation hurts (Ordinary ≫ Distilled) — 5 qualifying users

#### Case B — user 2008 (lists shown for seed 1)
- History: 62 earlier positives (50 used as input); 88 movies rated before (all excluded). Most recent input: Blood Simple (1984) | Prizzi's Honor (1985) | Angel Heart (1987) | Conversation, The (1974) | Serpico (1973) | Original Kings of Comedy, The (2000) | Almost Famous (2000) | Best in Show (2000) | Meet the Parents (2000) | Requiem for a Dream (2000)
- Target hour (53 movies, 6 less popular): Get Shorty (1995) | Leaving Las Vegas (1995) | Clerks (1994) | Shawshank Redemption, The (1994) | Bullets Over Broadway (1994) | Fugitive, The (1993) | In the Line of Fire (1993) | Schindler's List (1993) | Terminator 2: Judgment Day (1991) | Silence of the Lambs, The (1991) | Singin' in the Rain (1952) | Rear Window (1954) | Die Hard (1988) | Long Kiss Goodnight, The (1996) | Willy Wonka and the Chocolate Factory (1971) | Monty Python's Life of Brian (1979) | Reservoir Dogs (1992) | Monty Python and the Holy Grail (1974) | Bob Roberts (1992) | Delicatessen (1991) | Grifters, The (1990) | One Flew Over the Cuckoo's Nest (1975) | Raiders of the Lost Ark (1981) | Alien (1979) | Blues Brothers, The (1980) | Annie Hall (1977) | Sting, The (1973) | Harold and Maude (1971) | Terminator, The (1984) | Chinatown (1974) | Groundhog Day (1993) | Being There (1979) | M*A*S*H (1970) | Butch Cassidy and the Sundance Kid (1969) | Cape Fear (1962) | Jaws (1975) | Waiting for Guffman (1996) | Bulworth (1998) | Dangerous Liaisons (1988) | Saving Private Ryan (1998) | Untouchables, The (1987) | Player, The (1992) | Rushmore (1998) | And Now for Something Completely Different (1971) | Fight Club (1999) | Being John Malkovich (1999) | Midnight Run (1988) | Wonder Boys (2000) | Ghost Dog: The Way of the Samurai (1999) | Animal House (1978) | Me, Myself and Irene (2000) | Scary Movie (2000) | Tampopo (1986)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.5193, 0.5541, 0.5861] | 0.554 | 4/53 | 1 | **✓** Being John Malkovich (1999); **✓** Fight Club (1999); **✓** Annie Hall (1977); North by Northwest (1959); **✓** Chinatown (1974); Gladiator (2000); Chicken Run (2000); Blade Runner (1982); Croupier (1998); Talented Mr. Ripley, The (1999) |
| Ordinary Student | [0.5213, 0.568, 0.4315] | 0.568 | 5/53 | 1 | **✓** Being John Malkovich (1999); **✓** Annie Hall (1977); Casablanca (1942); Maltese Falcon, The (1941); North by Northwest (1959); Shakespeare in Love (1998); **✓** Rear Window (1954); **✓** Chinatown (1974); **✓** One Flew Over the Cuckoo's Nest (1975); Blade Runner (1982) |
| Distilled Student | [0.4233, 0.4383, 0.2985] | 0.438 | 4/53 | 1 | **✓** Being John Malkovich (1999); Star Wars: Episode IV - A New Hope (1977); Sixth Sense, The (1999); Shakespeare in Love (1998); **✓** Shawshank Redemption, The (1994); Erin Brockovich (2000); Chicken Run (2000); **✓** Raiders of the Lost Ark (1981); Gladiator (2000); **✓** Schindler's List (1993) |
| Popularity | — | 0.420 | 5/53 | 3 | Star Wars: Episode IV - A New Hope (1977); Star Wars: Episode V - The Empire Strikes Back (1980); **✓** Saving Private Ryan (1998); **✓** Raiders of the Lost Ark (1981); **✓** Silence of the Lambs, The (1991); Matrix, The (1999); Star Wars: Episode VI - Return of the Jedi (1983); Sixth Sense, The (1999); **✓** Terminator 2: Judgment Day (1991); **✓** Schindler's List (1993) |

#### Case B — user 1584 (lists shown for seed 0)
- History: 162 earlier positives (50 used as input); 331 movies rated before (all excluded). Most recent input: Batman Returns (1992) | Metro (1997) | Breakdown (1997) | Men in Black (1997) | Hunt for Red October, The (1990) | Starship Troopers (1997) | Godfather: Part III, The (1990) | Rush Hour (1998) | Dick Tracy (1990) | Falling Down (1993)
- Target hour (1 movies, 0 less popular): Magnolia (1999)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.3333, 0.0] | 0.000 | 0/1 | 28 | Blade Runner (1982); Fight Club (1999); 2001: A Space Odyssey (1968); Unforgiven (1992); Gladiator (2000); Erin Brockovich (2000); Cider House Rules, The (1999); Ghostbusters (1984); Wizard of Oz, The (1939); Psycho (1960) |
| Ordinary Student | [0.3333, 1.0, 0.3562] | 0.333 | 1/1 | 7 | Gladiator (2000); Forrest Gump (1994); Patriot, The (2000); Erin Brockovich (2000); Fight Club (1999); Shakespeare in Love (1998); **✓** Magnolia (1999); Ghostbusters (1984); Ferris Bueller's Day Off (1986); Good Will Hunting (1997) |
| Distilled Student | [0.3155, 0.3869, 0.3562] | 0.315 | 1/1 | 8 | Gladiator (2000); Patriot, The (2000); Forrest Gump (1994); Erin Brockovich (2000); Fight Club (1999); Shakespeare in Love (1998); Ghostbusters (1984); **✓** Magnolia (1999); Good Will Hunting (1997); Ferris Bueller's Day Off (1986) |
| Popularity | — | 0.000 | 0/1 | 50 | Shakespeare in Love (1998); Forrest Gump (1994); Ghostbusters (1984); Blade Runner (1982); One Flew Over the Cuckoo's Nest (1975); Casablanca (1942); Wizard of Oz, The (1939); 2001: A Space Odyssey (1968); Gladiator (2000); Babe (1995) |

### C. Both students fail (no hit in any seed) — 249 qualifying users

#### Case C — user 2454 (lists shown for seed 0)
- History: 107 earlier positives (50 used as input); 227 movies rated before (all excluded). Most recent input: NeverEnding Story, The (1984) | Untouchables, The (1987) | Santa Claus: The Movie (1985) | Entrapment (1999) | Superman (1978) | Big (1988) | Who Framed Roger Rabbit? (1988) | Muppet Movie, The (1979) | Great Muppet Caper, The (1981) | Good Morning, Vietnam (1987)
- Target hour (2 movies, 2 less popular): Karate Kid, The (1984) | Karate Kid, Part II, The (1986)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 | 0/2 | 345 | Sixth Sense, The (1999); Patriot, The (2000); Gladiator (2000); Abyss, The (1989); Ghostbusters (1984); Green Mile, The (1999); American Beauty (1999); X-Men (2000); Unforgiven (1992); Good Will Hunting (1997) |
| Ordinary Student | [0.0, 0.0, 0.0] | 0.000 | 0/2 | 348 | Gladiator (2000); Sixth Sense, The (1999); X-Men (2000); Patriot, The (2000); American Beauty (1999); Usual Suspects, The (1995); Green Mile, The (1999); Fargo (1996); Pulp Fiction (1994); Ghostbusters (1984) |
| Distilled Student | [0.0, 0.0, 0.0] | 0.000 | 0/2 | 393 | Sixth Sense, The (1999); Gladiator (2000); X-Men (2000); American Beauty (1999); Patriot, The (2000); Usual Suspects, The (1995); Pulp Fiction (1994); Fargo (1996); Green Mile, The (1999); Being John Malkovich (1999) |
| Popularity | — | 0.000 | 0/2 | 573 | American Beauty (1999); Sixth Sense, The (1999); Fargo (1996); Godfather, The (1972); L.A. Confidential (1997); Shakespeare in Love (1998); Being John Malkovich (1999); Pulp Fiction (1994); Alien (1979); Usual Suspects, The (1995) |

#### Case C — user 1717 (lists shown for seed 0)
- History: 108 earlier positives (50 used as input); 161 movies rated before (all excluded). Most recent input: Star Trek IV: The Voyage Home (1986) | Fifth Element, The (1997) | Back to the Future Part II (1989) | Nineteen Eighty-Four (1984) | Cube (1997) | Godzilla (Gojira) (1954) | Westworld (1973) | Planet of the Apes (1968) | Night of the Comet (1984) | Earth Vs. the Flying Saucers (1956)
- Target hour (2 movies, 2 less popular): Ghost Dog: The Way of the Samurai (1999) | Requiem for a Dream (2000)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 | 0/2 | 127 | Fargo (1996); High Fidelity (2000); Annie Hall (1977); L.A. Confidential (1997); Casablanca (1942); Graduate, The (1967); Young Frankenstein (1974); Amadeus (1984); Star Wars: Episode V - The Empire Strikes Back (1980); Being John Malkovich (1999) |
| Ordinary Student | [0.0, 0.0, 0.0] | 0.000 | 0/2 | 175 | Sixth Sense, The (1999); Being John Malkovich (1999); Fargo (1996); High Fidelity (2000); Gladiator (2000); Pulp Fiction (1994); Schindler's List (1993); Shawshank Redemption, The (1994); L.A. Confidential (1997); Star Wars: Episode V - The Empire Strikes Back (1980) |
| Distilled Student | [0.0, 0.0, 0.0] | 0.000 | 0/2 | 195 | Being John Malkovich (1999); Fargo (1996); Sixth Sense, The (1999); High Fidelity (2000); L.A. Confidential (1997); Erin Brockovich (2000); Pulp Fiction (1994); Schindler's List (1993); Gladiator (2000); Shawshank Redemption, The (1994) |
| Popularity | — | 0.000 | 0/2 | 782 | Star Wars: Episode V - The Empire Strikes Back (1980); Saving Private Ryan (1998); Sixth Sense, The (1999); Fargo (1996); Schindler's List (1993); Shawshank Redemption, The (1994); Princess Bride, The (1987); L.A. Confidential (1997); Being John Malkovich (1999); Pulp Fiction (1994) |

### D1. Teacher beats both students — 31 qualifying users

#### Case D1 — user 2849 (lists shown for seed 0)
- History: 111 earlier positives (50 used as input); 115 movies rated before (all excluded). Most recent input: Manhattan (1979) | Shakespeare in Love (1998) | American Beauty (1999) | Hard Day's Night, A (1964) | Sullivan's Travels (1942) | Crimes and Misdemeanors (1989) | General, The (1927) | City Lights (1931) | Dog Day Afternoon (1975) | Trouble in Paradise (1932)
- Target hour (33 movies, 6 less popular): Sense and Sensibility (1995) | Persuasion (1995) | Postino, Il (The Postman) (1994) | Like Water for Chocolate (Como agua para chocolate) (1992) | Much Ado About Nothing (1993) | Piano, The (1993) | Emma (1996) | Singin' in the Rain (1952) | American in Paris, An (1951) | Casablanca (1942) | My Fair Lady (1964) | Gone with the Wind (1939) | Notorious (1946) | Spellbound (1945) | Crying Game, The (1992) | Cinema Paradiso (1988) | Princess Bride, The (1987) | Graduate, The (1967) | When Harry Met Sally... (1989) | Shine (1996) | Chasing Amy (1997) | Witness (1985) | Out of Sight (1998) | West Side Story (1961) | Purple Rose of Cairo, The (1985) | Lady and the Tramp (1955) | Atlantic City (1980) | Say Anything... (1989) | Edward Scissorhands (1990) | Year of Living Dangerously (1982) | She's Gotta Have It (1986) | Place in the Sun, A (1951) | Prizzi's Honor (1985)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.2489, 0.2837, 0.0948] | 0.249 | 2/33 | 2 | Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963); **✓** Casablanca (1942); **✓** Graduate, The (1967); North by Northwest (1959); Psycho (1960); Chinatown (1974); Maltese Falcon, The (1941); Wizard of Oz, The (1939); Blade Runner (1982); Crumb (1994) |
| Ordinary Student | [0.0, 0.11, 0.0] | 0.000 | 0/33 | 15 | Fargo (1996); L.A. Confidential (1997); Sixth Sense, The (1999); Silence of the Lambs, The (1991); Erin Brockovich (2000); Schindler's List (1993); Pulp Fiction (1994); Shawshank Redemption, The (1994); Wizard of Oz, The (1939); Usual Suspects, The (1995) |
| Distilled Student | [0.0694, 0.0, 0.11] | 0.069 | 1/33 | 8 | Fargo (1996); L.A. Confidential (1997); Erin Brockovich (2000); Sixth Sense, The (1999); Silence of the Lambs, The (1991); Wizard of Oz, The (1939); Schindler's List (1993); **✓** Casablanca (1942); Pulp Fiction (1994); Magnolia (1999) |
| Popularity | — | 0.064 | 1/33 | 10 | Silence of the Lambs, The (1991); Matrix, The (1999); Star Wars: Episode VI - Return of the Jedi (1983); Sixth Sense, The (1999); Fargo (1996); Terminator 2: Judgment Day (1991); Schindler's List (1993); Shawshank Redemption, The (1994); Braveheart (1995); **✓** Princess Bride, The (1987) |

#### Case D1 — user 1941 (lists shown for seed 0)
- History: 524 earlier positives (50 used as input); 1302 movies rated before (all excluded). Most recent input: Sense and Sensibility (1995) | First Knight (1995) | It Could Happen to You (1994) | Wyatt Earp (1994) | Davy Crockett, King of the Wild Frontier (1955) | Graduate, The (1967) | All Quiet on the Western Front (1930) | From Here to Eternity (1953) | Simply Irresistible (1999) | Dying Young (1991)
- Target hour (1 movies, 0 less popular): Cider House Rules, The (1999)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [1.0, 0.3562, 1.0] | 1.000 | 1/1 | 1 | **✓** Cider House Rules, The (1999); Gladiator (2000); X-Men (2000); Any Given Sunday (1999); High Fidelity (2000); Shane (1953); Unforgiven (1992); Mansfield Park (1999); Almost Famous (2000); Shanghai Noon (2000) |
| Ordinary Student | [0.0, 0.0, 0.0] | 0.000 | 0/1 | 13 | American Beauty (1999); Being John Malkovich (1999); Gladiator (2000); High Fidelity (2000); X-Men (2000); Chicken Run (2000); Magnolia (1999); Almost Famous (2000); Fight Club (1999); Meet the Parents (2000) |
| Distilled Student | [0.2891, 0.0, 0.2891] | 0.289 | 1/1 | 10 | Being John Malkovich (1999); American Beauty (1999); High Fidelity (2000); Gladiator (2000); Chicken Run (2000); Magnolia (1999); X-Men (2000); Almost Famous (2000); Talented Mr. Ripley, The (1999); **✓** Cider House Rules, The (1999) |
| Popularity | — | 0.000 | 0/1 | 67 | American Beauty (1999); Being John Malkovich (1999); Monty Python and the Holy Grail (1974); Gladiator (2000); Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963); Christmas Story, A (1983); Twelve Monkeys (1995); Fight Club (1999); Clerks (1994); Reservoir Dogs (1992) |

### D2. Ordinary Student beats Teacher — 41 qualifying users

#### Case D2 — user 1227 (lists shown for seed 1)
- History: 8 earlier positives (8 used as input); 14 movies rated before (all excluded). Most recent input: Crying Game, The (1992) | Billy's Hollywood Screen Kiss (1997) | Fanny and Alexander (1982) | Urbania (2000) | Best in Show (2000) | Broken Hearts Club, The (2000) | Bank Dick, The (1940) | Requiem for a Dream (2000)
- Target hour (91 movies, 47 less popular): Usual Suspects, The (1995) | Postino, Il (The Postman) (1994) | White Balloon, The (Badkonake Sefid ) (1995) | Crumb (1994) | Devil in a Blue Dress (1995) | Jeffrey (1995) | Farinelli: il castrato (1994) | Hoop Dreams (1994) | Ladybird Ladybird (1994) | Like Water for Chocolate (Como agua para chocolate) (1992) | Pulp Fiction (1994) | Priest (1994) | Three Colors: Red (1994) | Three Colors: Blue (1993) | Three Colors: White (1994) | Muriel's Wedding (1994) | Bullets Over Broadway (1994) | Four Weddings and a Funeral (1994) | Lion King, The (1994) | Boys Life (1995) | Bronx Tale, A (1993) | Farewell My Concubine (1993) | In the Name of the Father (1993) | Naked (1993) | Philadelphia (1993) | Remains of the Day, The (1993) | Schindler's List (1993) | Short Cuts (1993) | Thirty-Two Short Films About Glenn Gould (1993) | War Room, The (1993) | Bhaji on the Beach (1993) | Fargo (1996) | Land and Freedom (Tierra y libertad) (1995) | World of Apu, The (Apur Sansar) (1959) | Lone Star (1996) | Bound (1996) | Wild Reeds (1994) | Big Night (1996) | Secrets & Lies (1996) | To Gillian on Her 37th Birthday (1996) | Beautiful Thing (1996) | Glengarry Glen Ross (1992) | Enchanted April (1991) | Grifters, The (1990) | Hear My Song (1991) | Paris Is Burning (1990) | GoodFellas (1990) | Boat, The (Das Boot) (1981) | Raise the Red Lantern (1991) | Breaking the Waves (1996) | Sling Blade (1996) | Cérémonie, La (1995) | Thieves (Voleurs, Les) (1996) | Kolya (1996) | Prisoner of the Mountains (Kavkazsky Plennik) (1996) | Boys Life 2 (1997) | Daytrippers, The (1996) | Love! Valour! Compassion! (1997) | My Own Private Idaho (1991) | L.A. Confidential (1997) | Ulee's Gold (1997) | Full Monty, The (1997) | Mrs. Brown (Her Majesty, Mrs. Brown) (1997) | Sliding Doors (1998) | Butcher Boy, The (1998) | My Life in Pink (Ma vie en rose) (1997) | Love and Death on Long Island (1997) | Spanish Prisoner, The (1997) | Live Flesh (1997) | Opposite of Sex, The (1998) | Smoke Signals (1998) | And the Band Played On (1993) | L.A. Story (1991) | Elizabeth (1998) | Shakespeare in Love (1998) | Thin Red Line, The (1998) | Get Real (1998) | Edge of Seventeen (1998) | Run Lola Run (Lola rennt) (1998) | Autumn Tale, An (Conte d'automne) (1998) | Sixth Sense, The (1999) | West Beirut (West Beyrouth) (1998) | American Beauty (1999) | Three Kings (1999) | Boys Don't Cry (1999) | Insider, The (1999) | Dead Again (1991) | All About My Mother (Todo Sobre Mi Madre) (1999) | Sweet and Lowdown (1999) | Cider House Rules, The (1999) | Howards End (1992)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.1952, 0.2399, 0.3977] | 0.240 | 3/91 | 3 | High Fidelity (2000); Being John Malkovich (1999); **✓** American Beauty (1999); Magnolia (1999); Boiler Room (2000); Election (1999); Chicken Run (2000); Croupier (1998); **✓** Fargo (1996); **✓** L.A. Confidential (1997) |
| Ordinary Student | [0.4885, 0.3885, 0.52] | 0.389 | 4/91 | 2 | Being John Malkovich (1999); **✓** Fargo (1996); **✓** American Beauty (1999); High Fidelity (2000); Godfather, The (1972); Annie Hall (1977); **✓** L.A. Confidential (1997); Casablanca (1942); **✓** Shakespeare in Love (1998); Magnolia (1999) |
| Distilled Student | [0.3341, 0.5416, 0.4789] | 0.542 | 5/91 | 1 | **✓** American Beauty (1999); Being John Malkovich (1999); **✓** Fargo (1996); High Fidelity (2000); Godfather, The (1972); **✓** Shakespeare in Love (1998); Star Wars: Episode IV - A New Hope (1977); **✓** L.A. Confidential (1997); Magnolia (1999); **✓** Sixth Sense, The (1999) |
| Popularity | — | 0.356 | 3/91 | 1 | **✓** American Beauty (1999); Star Wars: Episode IV - A New Hope (1977); Star Wars: Episode V - The Empire Strikes Back (1980); Saving Private Ryan (1998); Raiders of the Lost Ark (1981); Silence of the Lambs, The (1991); Matrix, The (1999); **✓** Sixth Sense, The (1999); **✓** Fargo (1996); Terminator 2: Judgment Day (1991) |

#### Case D2 — user 1584 (lists shown for seed 2)
- History: 162 earlier positives (50 used as input); 331 movies rated before (all excluded). Most recent input: Batman Returns (1992) | Metro (1997) | Breakdown (1997) | Men in Black (1997) | Hunt for Red October, The (1990) | Starship Troopers (1997) | Godfather: Part III, The (1990) | Rush Hour (1998) | Dick Tracy (1990) | Falling Down (1993)
- Target hour (1 movies, 0 less popular): Magnolia (1999)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.3333, 0.0] | 0.000 | 0/1 | 61 | Gladiator (2000); Blade Runner (1982); Erin Brockovich (2000); Psycho (1960); Butch Cassidy and the Sundance Kid (1969); Unforgiven (1992); Annie Hall (1977); Ghostbusters (1984); Citizen Kane (1941); Wizard of Oz, The (1939) |
| Ordinary Student | [0.3333, 1.0, 0.3562] | 0.356 | 1/1 | 6 | Gladiator (2000); Erin Brockovich (2000); Patriot, The (2000); Forrest Gump (1994); Shakespeare in Love (1998); **✓** Magnolia (1999); Ghostbusters (1984); Fight Club (1999); Blade Runner (1982); Ferris Bueller's Day Off (1986) |
| Distilled Student | [0.3155, 0.3869, 0.3562] | 0.356 | 1/1 | 6 | Gladiator (2000); Erin Brockovich (2000); Forrest Gump (1994); Shakespeare in Love (1998); Patriot, The (2000); **✓** Magnolia (1999); Ghostbusters (1984); Fight Club (1999); Blade Runner (1982); Wizard of Oz, The (1939) |
| Popularity | — | 0.000 | 0/1 | 50 | Shakespeare in Love (1998); Forrest Gump (1994); Ghostbusters (1984); Blade Runner (1982); One Flew Over the Cuckoo's Nest (1975); Casablanca (1942); Wizard of Oz, The (1939); 2001: A Space Odyssey (1968); Gladiator (2000); Babe (1995) |

### D3. Distilled Student beats Teacher — 46 qualifying users

#### Case D3 — user 5172 (lists shown for seed 0)
- History: 14 earlier positives (14 used as input); 50 movies rated before (all excluded). Most recent input: Lawrence of Arabia (1962) | Annie Hall (1977) | Man Who Would Be King, The (1975) | Men in Black (1997) | Mask of Zorro, The (1998) | Jumanji (1995) | Casper (1995) | Lost World: Jurassic Park, The (1997) | Romancing the Stone (1984) | Bear, The (1988)
- Target hour (1 movies, 0 less popular): High Fidelity (2000)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.5] | 0.000 | 0/1 | 295 | American Beauty (1999); Casablanca (1942); Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963); Godfather, The (1972); Shakespeare in Love (1998); Blade Runner (1982); Godfather: Part II, The (1974); L.A. Confidential (1997); Back to the Future (1985); Chicken Run (2000) |
| Ordinary Student | [0.301, 0.5, 0.301] | 0.301 | 1/1 | 9 | American Beauty (1999); Sixth Sense, The (1999); Being John Malkovich (1999); Fargo (1996); Silence of the Lambs, The (1991); Shawshank Redemption, The (1994); Schindler's List (1993); Pulp Fiction (1994); **✓** High Fidelity (2000); Gladiator (2000) |
| Distilled Student | [0.2891, 0.3869, 0.3869] | 0.289 | 1/1 | 10 | American Beauty (1999); Sixth Sense, The (1999); Being John Malkovich (1999); Fargo (1996); Silence of the Lambs, The (1991); Shawshank Redemption, The (1994); Pulp Fiction (1994); Schindler's List (1993); Gladiator (2000); **✓** High Fidelity (2000) |
| Popularity | — | 0.000 | 0/1 | 95 | American Beauty (1999); Saving Private Ryan (1998); Silence of the Lambs, The (1991); Matrix, The (1999); Sixth Sense, The (1999); Fargo (1996); Terminator 2: Judgment Day (1991); Schindler's List (1993); Shawshank Redemption, The (1994); Braveheart (1995) |

#### Case D3 — user 2878 (lists shown for seed 0)
- History: 371 earlier positives (50 used as input); 649 movies rated before (all excluded). Most recent input: Bone Collector, The (1999) | Robin Hood: Men in Tights (1993) | Dear God (1996) | Dancing at Lughnasa (1998) | After Life (1998) | Sister Act 2: Back in the Habit (1993) | Spellbound (1945) | Remains of the Day, The (1993) | Mina Tannenbaum (1994) | Anywhere But Here (1999)
- Target hour (2 movies, 0 less popular): Being John Malkovich (1999) | Talented Mr. Ripley, The (1999)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 | 0/2 | 64 | Unforgiven (1992); Mansfield Park (1999); Cider House Rules, The (1999); Chicken Run (2000); League of Their Own, A (1992); Last of the Mohicans, The (1992); Perfect Storm, The (2000); Manhattan (1979); Harold and Maude (1971); X-Men (2000) |
| Ordinary Student | [0.2184, 0.1934, 0.5641] | 0.218 | 1/2 | 6 | Manhattan (1979); Maltese Falcon, The (1941); Perfect Storm, The (2000); Sleeper (1973); L.A. Confidential (1997); **✓** Being John Malkovich (1999); On the Waterfront (1954); Godfather: Part II, The (1974); Erin Brockovich (2000); Usual Suspects, The (1995) |
| Distilled Student | [0.7904, 0.8066, 0.3066] | 0.790 | 2/2 | 1 | **✓** Being John Malkovich (1999); Erin Brockovich (2000); Maltese Falcon, The (1941); L.A. Confidential (1997); Chicken Run (2000); American Beauty (1999); Usual Suspects, The (1995); Godfather: Part II, The (1974); Manhattan (1979); **✓** Talented Mr. Ripley, The (1999) |
| Popularity | — | 0.204 | 1/2 | 7 | American Beauty (1999); Saving Private Ryan (1998); Silence of the Lambs, The (1991); Schindler's List (1993); Shawshank Redemption, The (1994); L.A. Confidential (1997); **✓** Being John Malkovich (1999); Fugitive, The (1993); Usual Suspects, The (1995); Godfather: Part II, The (1974) |

### E. Typical user (median Distilled − Ordinary difference) — 481 qualifying users

#### Case E — user 635 (lists shown for seed 0)
- History: 64 earlier positives (50 used as input); 70 movies rated before (all excluded). Most recent input: Key Largo (1948) | Prince of Tides, The (1991) | Honeymoon in Vegas (1992) | Sunshine (1999) | Coming Home (1978) | Chicken Run (2000) | Pawnbroker, The (1965) | Shane (1953) | Best in Show (2000) | Meet the Parents (2000)
- Target hour (27 movies, 11 less popular): Babe (1995) | Richard III (1995) | Postino, Il (The Postman) (1994) | Quiz Show (1994) | Searching for Bobby Fischer (1993) | Lone Star (1996) | Ghost and Mrs. Muir, The (1947) | Big Night (1996) | Get on the Bus (1996) | My Left Foot (1989) | Godfather: Part II, The (1974) | Once Upon a Time in America (1984) | Right Stuff, The (1983) | Gandhi (1982) | Room with a View, A (1986) | Ice Storm, The (1997) | Marty (1955) | French Connection, The (1971) | Tender Mercies (1983) | Desert Bloom (1986) | Frances (1982) | Boys Don't Cry (1999) | Insider, The (1999) | Night to Remember, A (1958) | Diner (1982) | Man with the Golden Arm, The (1955) | Phantom of the Opera, The (1943)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 | 0/27 | 15 | Being John Malkovich (1999); Magnolia (1999); Erin Brockovich (2000); High Fidelity (2000); Almost Famous (2000); Shakespeare in Love (1998); Manhattan (1979); Casablanca (1942); Talented Mr. Ripley, The (1999); Chinatown (1974) |
| Ordinary Student | [0.0, 0.0, 0.0] | 0.000 | 0/27 | 43 | Being John Malkovich (1999); Erin Brockovich (2000); Star Wars: Episode IV - A New Hope (1977); Sixth Sense, The (1999); L.A. Confidential (1997); High Fidelity (2000); Shawshank Redemption, The (1994); Raiders of the Lost Ark (1981); Usual Suspects, The (1995); Shakespeare in Love (1998) |
| Distilled Student | [0.0, 0.0, 0.0] | 0.000 | 0/27 | 33 | Being John Malkovich (1999); Erin Brockovich (2000); Star Wars: Episode IV - A New Hope (1977); L.A. Confidential (1997); Wizard of Oz, The (1939); High Fidelity (2000); Sixth Sense, The (1999); Magnolia (1999); Casablanca (1942); Shakespeare in Love (1998) |
| Popularity | — | 0.000 | 0/27 | 29 | Star Wars: Episode IV - A New Hope (1977); Star Wars: Episode V - The Empire Strikes Back (1980); Saving Private Ryan (1998); Raiders of the Lost Ark (1981); Matrix, The (1999); Star Wars: Episode VI - Return of the Jedi (1983); Sixth Sense, The (1999); Terminator 2: Judgment Day (1991); Schindler's List (1993); Shawshank Redemption, The (1994) |

#### Case E — user 639 (lists shown for seed 0)
- History: 55 earlier positives (50 used as input); 79 movies rated before (all excluded). Most recent input: Galaxy Quest (1999) | Patriot Games (1992) | Stop! Or My Mom Will Shoot (1992) | Mission to Mars (2000) | Where Eagles Dare (1969) | Erin Brockovich (2000) | Bloodsport (1988) | Predator (1987) | Guns of Navarone, The (1961) | Kelly's Heroes (1970)
- Target hour (9 movies, 4 less popular): Breakfast at Tiffany's (1961) | Pollyanna (1960) | Graduate, The (1967) | Cool Hand Luke (1967) | Doctor Zhivago (1965) | Kidnapped (1960) | Spartacus (1960) | To Sir with Love (1967) | Romeo and Juliet (1968)

| Model | NDCG@10 by seed | NDCG@10 (shown seed) | Hits | Best target rank | Top-10 (✓ = target) |
|---|---|---|---|---|---|
| Teacher | [0.0, 0.0, 0.0] | 0.000 | 0/9 | 263 | Star Wars: Episode VI - Return of the Jedi (1983); Unforgiven (1992); Back to the Future (1985); Green Mile, The (1999); Patriot, The (2000); Independence Day (ID4) (1996); X-Men (2000); Toy Story (1995); American Beauty (1999); Abyss, The (1989) |
| Ordinary Student | [0.0, 0.0, 0.0] | 0.000 | 0/9 | 124 | American Beauty (1999); Gladiator (2000); X-Men (2000); Shawshank Redemption, The (1994); Fargo (1996); Back to the Future (1985); Silence of the Lambs, The (1991); Being John Malkovich (1999); Usual Suspects, The (1995); Braveheart (1995) |
| Distilled Student | [0.0, 0.0, 0.0] | 0.000 | 0/9 | 138 | American Beauty (1999); Gladiator (2000); X-Men (2000); Fargo (1996); Shawshank Redemption, The (1994); Braveheart (1995); Being John Malkovich (1999); Silence of the Lambs, The (1991); Star Wars: Episode VI - Return of the Jedi (1983); Usual Suspects, The (1995) |
| Popularity | — | 0.000 | 0/9 | 57 | American Beauty (1999); Silence of the Lambs, The (1991); Star Wars: Episode VI - Return of the Jedi (1983); Fargo (1996); Schindler's List (1993); Shawshank Redemption, The (1994); Braveheart (1995); Godfather, The (1972); Princess Bride, The (1987); Back to the Future (1985) |
