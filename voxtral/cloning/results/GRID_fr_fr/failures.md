# GRID_fr_fr: failure modes

14645 scored takes over 30 sentences and 500 voices, each quoted at its **first** attempt (340 take(s) were retried, so this is the unaided number unless you asked for another).

- **420 runaway takes** (2.9 pct), meaning the audio ran at least 3x longer than that voice's own median speaking rate predicts. This is measured from the waveform, not from the transcript, so it does not depend on the ASR being right.
- **328 takes pinned at their token ceiling** (90.0 s, 327.7 s in this run), which is generation that never terminated and was cut off mid-word.

### The 25 hardest sentences

Median WER is across voices, so it measures the *sentence*: a high median means every voice struggled, which is a property of the text.

| sid | voices | median WER | max WER | runaways | words | «» | multi | digits | text |
|---|---|---|---|---|---|---|---|---|---|
| `f1857` | 500 | 31% | 1204% | 71 | 26 | yes | yes |  | Il a ajouté qu’« on ne devrait cependant pas leur demander d’assumer d… |
| `f1985` | 477 | 24% | 693% | 35 | 38 |  |  |  | Cela ressemble au ski de randonnée de type alpin, ainsi qu'à l'alpinis… |
| `f1854` | 478 | 20% | 430% | 1 | 18 |  |  | yes | Le véhicule lui-même a été enlevé du lieu de l'accident vers 12 h 00 G… |
| `f1915` | 477 | 19% | 496% | 16 | 25 |  | yes | yes | Vous pouvez utiliser des boda-boda (moto taxi) pour vous déplacer dans… |
| `f1758` | 500 | 18% | 500% | 5 | 25 |  | yes | yes | L’archipel se trouve à 120 km au nord de la péninsule. L’île du Roi-Ge… |
| `f1900` | 500 | 17% | 803% | 30 | 28 |  | yes |  | En réalité, ce n'est pas facile du tout à trouver, même si on sait que… |
| `f1967` | 500 | 17% | 1508% | 56 | 38 | yes |  |  | Layton avait demandé des changements au sujet du projet de loi environ… |
| `f1744` | 478 | 16% | 511% | 2 | 19 |  |  |  | En ce qui concerne les inversions magnétiques, plus le nombre de Rossb… |
| `f1978` | 477 | 15% | 769% | 0 | 12 |  |  |  | Pour les Springboks, ce fut la fin d'une série de cinq défaites.… |
| `f1963` | 477 | 15% | 447% | 34 | 36 |  | yes |  | En repassant les vêtements humides, on peut les faire sécher plus faci… |
| `f1965` | 500 | 14% | 527% | 0 | 22 |  |  |  | Presque toutes les plages sont sablonneuses et permettent de se baigne… |
| `f1940` | 486 | 11% | 563% | 29 | 36 | yes |  |  | Tout bien considéré, nous ne devrions pas être surpris si nos propres … |
| `f1795` | 477 | 10% | 471% | 9 | 37 |  |  | yes | Depuis 1988, les urnes doivent être transparentes afin que les électeu… |
| `f1779` | 500 | 10% | 1229% | 18 | 20 |  | yes |  | L’annonce a été faite après que M. Trump ait eu une conversation télép… |
| `f1790` | 477 | 8% | 811% | 34 | 34 | yes | yes |  | Son travail est d'une telle qualité et d'un tel niveau de détail qu'il… |
| `f1941` | 477 | 8% | 685% | 1 | 12 |  |  |  | Ces couples peuvent choisir de faire un projet d’adoption pour leur bé… |
| `f1775` | 500 | 7% | 550% | 34 | 21 |  |  |  | L'usage de l'enregistrement vidéo a mené à de grandes découvertes dans… |
| `f1767` | 477 | 5% | 616% | 0 | 17 |  |  |  | C'est une bonne occasion d'admirer les aurores boréales, car le ciel s… |
| `f1973` | 500 | 5% | 595% | 14 | 41 | yes |  |  | Mais, situé dans les « tropiques élevées » à seulement quelques degrés… |
| `f1820` | 500 | 5% | 567% | 0 | 17 |  |  |  | Les gens écrivent maintenant des messages sur des écrans d'ordinateur,… |
| `f1794` | 478 | 5% | 643% | 1 | 21 |  |  |  | Une civilisation est une culture singulière partagée par un groupe imp… |
| `f1890` | 500 | 5% | 682% | 3 | 21 |  |  |  | La plupart des télescopes de recherche modernes sont d'énormes infrast… |
| `f1818` | 477 | 4% | 504% | 2 | 23 |  |  |  | Les gens n'anticipent peut-être pas que la patience et la compréhensio… |
| `f1863` | 500 | 3% | 443% | 5 | 34 |  | yes |  | Le centre de la méditation tibétaine est le yoga de la déité. C'est gr… |
| `f1809` | 500 | 2% | 415% | 6 | 38 |  | yes |  | Les croisillons ont été introduits assez tôt pour maintenir les pistes… |

### Error rate by text feature

Each row is every take whose sentence has that property. `runaway` is the share of those takes that degenerated. A feature that raises the median raises it for all voices at once and is a corpus property; a feature that raises only the mean and the runaway rate is a rare catastrophic trigger, which is the more dangerous kind for dataset generation.

| group | sentences | takes | median WER | mean WER | runaway |
|---|---|---|---|---|---|
| all takes | 30 | 14645 | 9.1% | 29.1% | 2.9% |
| with guillemets «» | 5 | 2463 | 13.9% | 46.5% | 8.3% |
| without guillemets «» | 25 | 12182 | 7.7% | 25.6% | 1.8% |
| with several sentences | 10 | 4931 | 11.1% | 37.4% | 4.7% |
| without several sentences | 20 | 9714 | 7.7% | 24.9% | 1.9% |
| with digits | 4 | 1932 | 15.0% | 31.0% | 1.6% |
| without digits | 26 | 12713 | 7.7% | 28.8% | 3.1% |
| with parentheses | 2 | 977 | 10.0% | 27.6% | 3.1% |
| without parentheses | 28 | 13668 | 9.1% | 29.2% | 2.9% |
| with nbsp / thin space | 9 | 4394 | 17.2% | 50.4% | 7.4% |
| without nbsp / thin space | 21 | 10251 | 5.3% | 20.0% | 0.9% |
| 0 to 20 words | 8 | 3864 | 9.1% | 22.7% | 0.1% |
| 20 to 30 words | 12 | 5887 | 9.1% | 30.5% | 3.1% |
| 30 to 40 words | 9 | 4394 | 9.8% | 34.3% | 5.0% |
| 40 to 65 words | 1 | 500 | 5.0% | 16.7% | 2.8% |

### Failure by construction

Same takes, grouped by how the voice was built rather than by which voice it is. `semantic donor` is the voice a hybrid took its semantic code column from, which is what lends it the ability to pronounce French at all.

| group | voices | takes | median WER | mean WER | p95 WER | runaway |
|---|---|---|---|---|---|---|
| kind: base | 20 | 600 | 5.0% | 9.2% | 30.0% | 0.0% |
| kind: base, runaways removed | 20 | 600 | 5.0% | 9.2% | 30.0% | 0.0% |
| kind: hybrid | 380 | 11295 | 7.7% | 23.2% | 96.4% | 2.9% |
| kind: hybrid, runaways removed | 380 | 10969 | 7.7% | 17.1% | 70.0% | 0.0% |
| kind: mixn | 100 | 2750 | 18.1% | 57.9% | 204.9% | 3.4% |
| kind: mixn, runaways removed | 100 | 2656 | 15.6% | 54.5% | 187.8% | 0.0% |
| semantic donor: ar_male | 27 | 795 | 7.7% | 33.4% | 182.5% | 6.3% |
| semantic donor: casual_female | 24 | 688 | 9.5% | 24.0% | 100.0% | 1.6% |
| semantic donor: casual_male | 22 | 644 | 9.1% | 24.5% | 100.0% | 2.8% |
| semantic donor: cheerful_female | 25 | 719 | 11.1% | 41.1% | 166.7% | 4.6% |
| semantic donor: de_female | 24 | 720 | 13.9% | 41.3% | 107.7% | 2.8% |
| semantic donor: de_male | 22 | 645 | 10.0% | 41.6% | 196.4% | 2.0% |
| semantic donor: es_female | 22 | 660 | 10.7% | 28.0% | 100.0% | 2.1% |
| semantic donor: es_male | 25 | 723 | 11.4% | 26.6% | 97.5% | 1.2% |
| semantic donor: fr_female | 24 | 705 | 3.6% | 22.6% | 100.0% | 6.2% |
| semantic donor: fr_male | 24 | 689 | 3.9% | 21.4% | 125.0% | 5.1% |
| semantic donor: hi_female | 26 | 750 | 6.2% | 26.3% | 120.7% | 4.4% |
| semantic donor: hi_male | 23 | 690 | 9.1% | 31.8% | 160.0% | 3.2% |
| semantic donor: it_female | 25 | 750 | 5.7% | 20.2% | 100.0% | 1.2% |
| semantic donor: it_male | 20 | 584 | 12.5% | 31.7% | 119.2% | 2.7% |
| semantic donor: neutral_female | 26 | 732 | 9.6% | 25.9% | 100.0% | 1.8% |
| semantic donor: neutral_male | 25 | 735 | 9.5% | 38.0% | 152.5% | 2.0% |
| semantic donor: nl_female | 23 | 690 | 9.1% | 27.6% | 100.0% | 2.0% |
| semantic donor: nl_male | 24 | 704 | 10.5% | 32.5% | 110.3% | 3.1% |
| semantic donor: pt_female | 23 | 690 | 7.7% | 21.7% | 100.0% | 0.9% |
| semantic donor: pt_male | 26 | 732 | 13.6% | 38.8% | 142.9% | 3.1% |

### Derived voice against the voice it copied

Every derived voice next to the donor it took its speaker identity from (the acoustic parent of a hybrid, the dominant component of a mix), on the same sentences. `x / y` is derived / donor. A derived voice only earns its place if it beats this row, because the donor is already available and costs nothing.

Of 480 pairs: **99 beat their donor on the median sentence**, 75 on the mean, and **192 degenerate more often than their donor does**.

| derived | donor | median WER | mean WER | runaway | words/s |
|---|---|---|---|---|---|
| `h_frf_esm` | `es_male` | 0.0% / 5.9% | 21.9% / 10.6% | 6.7% / 0.0% | 2.65 / 2.15 |
| `h_frf_frm` | `fr_male` | 0.0% / 0.0% | 3.2% / 2.9% | 0.0% / 0.0% | 2.55 / 2.63 |
| `h_frm_chf` | `cheerful_female` | 0.0% / 5.3% | 20.4% / 7.3% | 3.3% / 0.0% | 1.55 / 1.61 |
| `h_frm_frf` | `fr_female` | 0.0% / 0.0% | 4.2% / 4.9% | 0.0% / 0.0% | 2.92 / 2.86 |
| `h_frm_nlf` | `nl_female` | 0.0% / 8.0% | 24.0% / 9.3% | 10.0% / 0.0% | 2.75 / 2.34 |
| `h_itf_arm` | `ar_male` | 0.0% / 2.8% | 4.3% / 7.8% | 0.0% / 0.0% | 2.52 / 2.34 |
| `h_itf_frm` | `fr_male` | 0.0% / 0.0% | 3.3% / 2.9% | 0.0% / 0.0% | 2.31 / 2.63 |
| `x_frf_caf_nlm` | `fr_female` | 0.0% / 0.0% | 4.7% / 4.9% | 0.0% / 0.0% | 2.77 / 2.86 |
| `x_frf_cam_esm_ptf` | `fr_female` | 0.0% / 0.0% | 8.2% / 4.9% | 3.3% / 0.0% | 2.93 / 2.86 |
| `x_frf_nef_chf_ptm_def` | `fr_female` | 0.0% / 0.0% | 7.3% / 4.9% | 0.0% / 0.0% | 2.63 / 2.86 |
| `x_frf_nlf_nem` | `fr_female` | 0.0% / 0.0% | 3.5% / 4.9% | 0.0% / 0.0% | 2.81 / 2.86 |
| `h_frm_arm` | `ar_male` | 1.2% / 2.8% | 4.7% / 7.8% | 0.0% / 0.0% | 2.68 / 2.34 |
| `h_frm_caf` | `casual_female` | 1.2% / 7.8% | 19.3% / 11.2% | 3.3% / 0.0% | 2.13 / 1.84 |
| `h_frm_def` | `de_female` | 1.2% / 5.4% | 16.5% / 10.1% | 3.3% / 0.0% | 2.37 / 2.43 |
| `x_frf_him_nem_dem` | `fr_female` | 1.2% / 0.0% | 9.5% / 4.9% | 3.3% / 0.0% | 2.71 / 2.86 |
| `x_frm_dem_esf` | `fr_male` | 1.2% / 0.0% | 4.2% / 2.9% | 0.0% / 0.0% | 2.29 / 2.63 |
| `x_frm_itf_itm_cam` | `fr_male` | 1.2% / 0.0% | 2.8% / 2.9% | 0.0% / 0.0% | 2.54 / 2.63 |
| `h_frf_ptm` | `pt_male` | 1.8% / 6.7% | 33.0% / 7.5% | 16.7% / 0.0% | 2.15 / 2.07 |
| `h_nem_arm` | `ar_male` | 2.6% / 2.8% | 5.6% / 7.8% | 0.0% / 0.0% | 2.31 / 2.34 |
| `h_frm_esm` | `es_male` | 2.6% / 5.9% | 13.4% / 10.6% | 3.3% / 0.0% | 2.76 / 2.15 |
| `h_frm_itf` | `it_female` | 2.6% / 3.8% | 21.8% / 6.2% | 3.3% / 0.0% | 1.99 / 2.19 |
| `h_itf_def` | `de_female` | 2.6% / 5.4% | 6.9% / 10.1% | 0.0% / 0.0% | 2.65 / 2.43 |
| `h_frf_hif` | `hi_female` | 2.6% / 5.0% | 5.4% / 6.3% | 0.0% / 0.0% | 2.31 / 2.06 |
| `h_ptm_nlm` | `nl_male` | 2.6% / 4.7% | 4.8% / 7.5% | 0.0% / 0.0% | 2.06 / 2.04 |
| `x_arm_chf_esf_ptf` | `ar_male` | 2.7% / 2.8% | 6.5% / 7.8% | 0.0% / 0.0% | 2.28 / 2.34 |
| `h_frf_arm` | `ar_male` | 2.7% / 2.8% | 3.5% / 7.8% | 0.0% / 0.0% | 2.46 / 2.34 |
| `h_dem_nlm` | `nl_male` | 2.7% / 4.7% | 5.0% / 7.5% | 0.0% / 0.0% | 2.07 / 2.04 |
| `h_itf_frf` | `fr_female` | 2.8% / 0.0% | 8.6% / 4.9% | 0.0% / 0.0% | 2.61 / 2.86 |
| `x_arm_cam_itf` | `ar_male` | 2.8% / 2.8% | 5.4% / 7.8% | 0.0% / 0.0% | 2.38 / 2.34 |
| `h_frf_nlm` | `nl_male` | 3.0% / 4.7% | 21.5% / 7.5% | 13.3% / 0.0% | 2.06 / 2.04 |
| `h_ptm_esf` | `es_female` | 3.1% / 6.2% | 7.4% / 11.4% | 0.0% / 0.0% | 1.96 / 2.03 |
| `x_hif_nlf_frf_chf` | `hi_female` | 3.2% / 5.0% | 6.2% / 6.3% | 0.0% / 0.0% | 2.15 / 2.06 |
| `h_itf_chf` | `cheerful_female` | 3.2% / 5.3% | 9.2% / 7.3% | 0.0% / 0.0% | 1.73 / 1.61 |
| `h_nef_nlm` | `nl_male` | 3.2% / 4.7% | 6.1% / 7.5% | 0.0% / 0.0% | 2.18 / 2.04 |
| `h_frm_hif` | `hi_female` | 3.2% / 5.0% | 6.1% / 6.3% | 0.0% / 0.0% | 2.25 / 2.06 |
| `x_hif_ptm_chf_nem_nlm` | `hi_female` | 3.2% / 5.0% | 5.9% / 6.3% | 0.0% / 0.0% | 2.10 / 2.06 |
| `x_hif_ptf_esm` | `hi_female` | 3.2% / 5.0% | 7.2% / 6.3% | 0.0% / 0.0% | 2.11 / 2.06 |
| `h_nem_chf` | `cheerful_female` | 3.4% / 5.3% | 6.8% / 7.3% | 0.0% / 0.0% | 1.60 / 1.61 |
| `h_ptf_nlf` | `nl_female` | 3.4% / 8.0% | 7.6% / 9.3% | 0.0% / 0.0% | 2.23 / 2.34 |
| `x_arm_nem_hif` | `ar_male` | 3.5% / 2.8% | 5.7% / 7.8% | 0.0% / 0.0% | 2.40 / 2.34 |
| `h_nef_frf` | `fr_female` | 3.5% / 0.0% | 8.2% / 4.9% | 0.0% / 0.0% | 2.57 / 2.86 |
| `h_him_arm` | `ar_male` | 3.6% / 2.8% | 5.7% / 7.8% | 0.0% / 0.0% | 2.18 / 2.34 |
| `h_ptf_arm` | `ar_male` | 3.6% / 2.8% | 6.0% / 7.8% | 0.0% / 0.0% | 2.07 / 2.34 |
| `h_caf_frf` | `fr_female` | 3.7% / 0.0% | 8.6% / 4.9% | 0.0% / 0.0% | 2.51 / 2.86 |
| `h_frf_him` | `hi_male` | 3.7% / 6.2% | 6.1% / 10.5% | 0.0% / 0.0% | 1.74 / 1.77 |
| `h_itf_nlf` | `nl_female` | 3.7% / 8.0% | 5.2% / 9.3% | 0.0% / 0.0% | 2.66 / 2.34 |
| `h_itf_nlm` | `nl_male` | 3.7% / 4.7% | 5.2% / 7.5% | 0.0% / 0.0% | 2.28 / 2.04 |
| `h_nlf_frm` | `fr_male` | 3.7% / 0.0% | 6.9% / 2.9% | 0.0% / 0.0% | 2.52 / 2.63 |
| `h_ptm_chf` | `cheerful_female` | 3.7% / 5.3% | 9.9% / 7.3% | 0.0% / 0.0% | 1.45 / 1.61 |
| `x_arm_chf_itf_nlf_frm` | `ar_male` | 3.7% / 2.8% | 10.8% / 7.8% | 0.0% / 0.0% | 2.44 / 2.34 |
| `h_nlf_frf` | `fr_female` | 3.8% / 0.0% | 7.0% / 4.9% | 0.0% / 0.0% | 2.44 / 2.86 |
| `h_nlm_frm` | `fr_male` | 3.8% / 0.0% | 6.2% / 2.9% | 0.0% / 0.0% | 2.44 / 2.63 |
| `h_hif_arm` | `ar_male` | 3.9% / 2.8% | 6.0% / 7.8% | 0.0% / 0.0% | 2.44 / 2.34 |
| `h_ptf_esf` | `es_female` | 3.9% / 6.2% | 7.1% / 11.4% | 0.0% / 0.0% | 2.00 / 2.03 |
| `h_nlf_nlm` | `nl_male` | 4.1% / 4.7% | 7.0% / 7.5% | 0.0% / 0.0% | 2.06 / 2.04 |
| `x_hif_nlm_esf` | `hi_female` | 4.1% / 5.0% | 8.5% / 6.3% | 0.0% / 0.0% | 2.06 / 2.06 |
| `h_itf_him` | `hi_male` | 4.1% / 6.2% | 8.4% / 10.5% | 0.0% / 0.0% | 1.73 / 1.77 |
| `h_def_nlm` | `nl_male` | 4.2% / 4.7% | 5.6% / 7.5% | 0.0% / 0.0% | 2.18 / 2.04 |
| `h_caf_arm` | `ar_male` | 4.3% / 2.8% | 8.0% / 7.8% | 0.0% / 0.0% | 2.21 / 2.34 |
| `h_dem_frm` | `fr_male` | 4.3% / 0.0% | 7.9% / 2.9% | 0.0% / 0.0% | 2.52 / 2.63 |
| `h_frf_itm` | `it_male` | 4.3% / 7.0% | 33.8% / 9.6% | 6.7% / 0.0% | 2.43 / 2.35 |
| `h_nlf_ptm` | `pt_male` | 4.3% / 6.7% | 7.4% / 7.5% | 0.0% / 0.0% | 2.08 / 2.07 |
| `x_frm_chf_nlm` | `fr_male` | 4.3% / 0.0% | 4.6% / 2.9% | 0.0% / 0.0% | 2.43 / 2.63 |
| `h_frf_dem` | `de_male` | 4.3% / 6.7% | 30.1% / 14.0% | 10.0% / 0.0% | 2.22 / 2.40 |
| `h_itf_hif` | `hi_female` | 4.4% / 5.0% | 7.4% / 6.3% | 0.0% / 0.0% | 2.09 / 2.06 |
| `h_nem_def` | `de_female` | 4.4% / 5.4% | 7.3% / 10.1% | 0.0% / 0.0% | 2.57 / 2.43 |
| `h_ptf_frm` | `fr_male` | 4.4% / 0.0% | 7.2% / 2.9% | 0.0% / 0.0% | 2.18 / 2.63 |
| `h_frf_chf` | `cheerful_female` | 4.5% / 5.3% | 27.7% / 7.3% | 13.3% / 0.0% | 1.71 / 1.61 |
| `h_ptf_nlm` | `nl_male` | 4.5% / 4.7% | 6.1% / 7.5% | 0.0% / 0.0% | 2.01 / 2.04 |
| `h_caf_frm` | `fr_male` | 4.7% / 0.0% | 9.1% / 2.9% | 0.0% / 0.0% | 2.40 / 2.63 |
| `h_esf_frm` | `fr_male` | 4.7% / 0.0% | 7.8% / 2.9% | 0.0% / 0.0% | 2.54 / 2.63 |
| `h_nef_arm` | `ar_male` | 4.7% / 2.8% | 6.2% / 7.8% | 0.0% / 0.0% | 2.09 / 2.34 |
| `h_nlf_arm` | `ar_male` | 4.7% / 2.8% | 5.8% / 7.8% | 0.0% / 0.0% | 2.17 / 2.34 |
| `h_ptf_itm` | `it_male` | 4.7% / 7.0% | 7.0% / 9.6% | 0.0% / 0.0% | 2.05 / 2.35 |
| `x_itf_frm_nem` | `it_female` | 4.7% / 3.8% | 5.6% / 6.2% | 0.0% / 0.0% | 2.42 / 2.19 |
| `h_cam_frf` | `fr_female` | 4.7% / 0.0% | 8.8% / 4.9% | 0.0% / 0.0% | 2.77 / 2.86 |
| `h_frm_him` | `hi_male` | 4.7% / 6.2% | 8.5% / 10.5% | 0.0% / 0.0% | 1.70 / 1.77 |
| `h_itm_chf` | `cheerful_female` | 4.7% / 5.3% | 9.4% / 7.3% | 0.0% / 0.0% | 1.49 / 1.61 |
| `x_hif_chf_nem` | `hi_female` | 4.7% / 5.0% | 9.7% / 6.3% | 3.3% / 0.0% | 2.23 / 2.06 |
| `h_cam_chf` | `cheerful_female` | 4.8% / 5.3% | 7.4% / 7.3% | 0.0% / 0.0% | 1.50 / 1.61 |
| `h_cam_def` | `de_female` | 4.8% / 5.4% | 7.9% / 10.1% | 0.0% / 0.0% | 2.40 / 2.43 |
| `h_frf_caf` | `casual_female` | 4.8% / 7.8% | 19.5% / 11.2% | 3.3% / 0.0% | 1.79 / 1.84 |
| `h_frm_dem` | `de_male` | 4.8% / 6.7% | 24.0% / 14.0% | 3.3% / 0.0% | 2.37 / 2.40 |
| `h_nef_frm` | `fr_male` | 4.8% / 0.0% | 7.3% / 2.9% | 0.0% / 0.0% | 2.41 / 2.63 |
| `h_ptm_arm` | `ar_male` | 4.8% / 2.8% | 8.9% / 7.8% | 0.0% / 0.0% | 1.85 / 2.34 |
| `h_him_nlf` | `nl_female` | 4.8% / 8.0% | 12.7% / 9.3% | 3.3% / 0.0% | 2.07 / 2.34 |
| `h_dem_arm` | `ar_male` | 4.8% / 2.8% | 7.7% / 7.8% | 0.0% / 0.0% | 2.15 / 2.34 |
| `h_itm_arm` | `ar_male` | 4.8% / 2.8% | 8.5% / 7.8% | 0.0% / 0.0% | 1.99 / 2.34 |
| `h_nef_def` | `de_female` | 4.8% / 5.4% | 10.9% / 10.1% | 0.0% / 0.0% | 2.42 / 2.43 |
| `h_ptf_nem` | `neutral_male` | 4.8% / 4.9% | 8.9% / 7.7% | 0.0% / 0.0% | 1.76 / 2.07 |
| `x_arm_esf_hif_dem` | `ar_male` | 4.8% / 2.8% | 6.6% / 7.8% | 0.0% / 0.0% | 2.71 / 2.34 |
| `h_dem_def` | `de_female` | 4.9% / 5.4% | 7.4% / 10.1% | 0.0% / 0.0% | 2.54 / 2.43 |
| `h_dem_ptm` | `pt_male` | 4.9% / 6.7% | 7.9% / 7.5% | 0.0% / 0.0% | 2.25 / 2.07 |
| `x_itf_itm_caf` | `it_female` | 4.9% / 3.8% | 11.6% / 6.2% | 0.0% / 0.0% | 2.07 / 2.19 |
| `h_nlm_frf` | `fr_female` | 4.9% / 0.0% | 9.8% / 4.9% | 0.0% / 0.0% | 2.45 / 2.86 |
| `h_frf_nem` | `neutral_male` | 4.9% / 4.9% | 25.3% / 7.7% | 3.3% / 0.0% | 1.92 / 2.07 |
| `h_caf_hif` | `hi_female` | 4.9% / 5.0% | 8.7% / 6.3% | 0.0% / 0.0% | 2.01 / 2.06 |
| `h_caf_him` | `hi_male` | 4.9% / 6.2% | 11.4% / 10.5% | 0.0% / 0.0% | 1.68 / 1.77 |
| `h_chf_frm` | `fr_male` | 4.9% / 0.0% | 6.3% / 2.9% | 0.0% / 0.0% | 2.35 / 2.63 |
| `h_itf_ptm` | `pt_male` | 4.9% / 6.7% | 8.1% / 7.5% | 0.0% / 0.0% | 2.28 / 2.07 |
| `h_nem_nlm` | `nl_male` | 4.9% / 4.7% | 6.0% / 7.5% | 0.0% / 0.0% | 2.30 / 2.04 |
| `h_nlf_esm` | `es_male` | 4.9% / 5.9% | 28.7% / 10.6% | 6.7% / 0.0% | 2.01 / 2.15 |
| `h_ptm_frm` | `fr_male` | 4.9% / 0.0% | 8.0% / 2.9% | 0.0% / 0.0% | 2.14 / 2.63 |
| `x_arm_nlm_itm_chf` | `ar_male` | 4.9% / 2.8% | 9.1% / 7.8% | 0.0% / 0.0% | 2.54 / 2.34 |
| `x_hif_nlf_nem` | `hi_female` | 4.9% / 5.0% | 6.7% / 6.3% | 0.0% / 0.0% | 2.25 / 2.06 |
| `h_cam_arm` | `ar_male` | 5.0% / 2.8% | 8.6% / 7.8% | 0.0% / 0.0% | 2.35 / 2.34 |
| `h_caf_chf` | `cheerful_female` | 5.0% / 5.3% | 8.3% / 7.3% | 0.0% / 0.0% | 1.65 / 1.61 |
| `h_esf_frf` | `fr_female` | 5.0% / 0.0% | 10.2% / 4.9% | 0.0% / 0.0% | 2.49 / 2.86 |
| `h_frm_ptm` | `pt_male` | 5.0% / 6.7% | 15.1% / 7.5% | 0.0% / 0.0% | 2.07 / 2.07 |
| `h_hif_frm` | `fr_male` | 5.0% / 0.0% | 17.3% / 2.9% | 6.7% / 0.0% | 2.23 / 2.63 |
| `h_nem_frf` | `fr_female` | 5.0% / 0.0% | 6.2% / 4.9% | 0.0% / 0.0% | 2.60 / 2.86 |
| `x_esf_caf_dem_nlm` | `es_female` | 5.0% / 6.2% | 8.5% / 11.4% | 0.0% / 0.0% | 1.95 / 2.03 |
| `h_dem_hif` | `hi_female` | 5.1% / 5.0% | 11.8% / 6.3% | 0.0% / 0.0% | 1.99 / 2.06 |
| `h_nem_hif` | `hi_female` | 5.1% / 5.0% | 8.3% / 6.3% | 0.0% / 0.0% | 2.10 / 2.06 |
| `h_arm_ptf` | `pt_female` | 5.1% / 7.6% | 19.1% / 10.9% | 3.3% / 0.0% | 2.29 / 2.15 |
| `h_hif_nlf` | `nl_female` | 5.1% / 8.0% | 34.3% / 9.3% | 3.3% / 0.0% | 2.15 / 2.34 |
| `h_him_hif` | `hi_female` | 5.1% / 5.0% | 8.2% / 6.3% | 0.0% / 0.0% | 2.12 / 2.06 |
| `h_nef_chf` | `cheerful_female` | 5.1% / 5.3% | 7.6% / 7.3% | 0.0% / 0.0% | 1.51 / 1.61 |
| `h_nlf_chf` | `cheerful_female` | 5.1% / 5.3% | 7.5% / 7.3% | 0.0% / 0.0% | 1.45 / 1.61 |
| `h_ptf_def` | `de_female` | 5.1% / 5.4% | 9.1% / 10.1% | 0.0% / 0.0% | 2.20 / 2.43 |
| `h_ptm_frf` | `fr_female` | 5.1% / 0.0% | 11.2% / 4.9% | 0.0% / 0.0% | 2.30 / 2.86 |
| `x_hif_caf_nlm_frf` | `hi_female` | 5.1% / 5.0% | 8.9% / 6.3% | 0.0% / 0.0% | 2.07 / 2.06 |
| `h_frm_ptf` | `pt_female` | 5.2% / 7.6% | 14.3% / 10.9% | 3.3% / 0.0% | 2.38 / 2.15 |
| `x_itf_frf_esf_caf_nlm` | `it_female` | 5.2% / 3.8% | 13.6% / 6.2% | 3.3% / 0.0% | 2.30 / 2.19 |
| `h_def_nlf` | `nl_female` | 5.3% / 8.0% | 8.6% / 9.3% | 0.0% / 0.0% | 2.42 / 2.34 |
| `h_esm_itm` | `it_male` | 5.3% / 7.0% | 8.0% / 9.6% | 0.0% / 0.0% | 2.25 / 2.35 |
| `h_frm_nlm` | `nl_male` | 5.3% / 4.7% | 38.9% / 7.5% | 6.7% / 0.0% | 2.24 / 2.04 |
| `h_hif_nlm` | `nl_male` | 5.3% / 4.7% | 54.1% / 7.5% | 10.0% / 0.0% | 2.12 / 2.04 |
| `h_chf_arm` | `ar_male` | 5.3% / 2.8% | 7.7% / 7.8% | 0.0% / 0.0% | 2.23 / 2.34 |
| `h_esf_chf` | `cheerful_female` | 5.3% / 5.3% | 8.6% / 7.3% | 0.0% / 0.0% | 1.43 / 1.61 |
| `h_nlm_esm` | `es_male` | 5.4% / 5.9% | 17.2% / 10.6% | 3.3% / 0.0% | 2.11 / 2.15 |
| `h_ptm_hif` | `hi_female` | 5.4% / 5.0% | 9.5% / 6.3% | 0.0% / 0.0% | 1.76 / 2.06 |
| `h_frf_def` | `de_female` | 5.4% / 5.4% | 50.4% / 10.1% | 13.3% / 0.0% | 2.48 / 2.43 |
| `h_nef_itf` | `it_female` | 5.4% / 3.8% | 15.9% / 6.2% | 0.0% / 0.0% | 1.91 / 2.19 |
| `h_him_esm` | `es_male` | 5.5% / 5.9% | 13.5% / 10.6% | 3.3% / 0.0% | 2.42 / 2.15 |
| `h_itm_nlm` | `nl_male` | 5.5% / 4.7% | 10.6% / 7.5% | 0.0% / 0.0% | 2.18 / 2.04 |
| `h_ptf_ptm` | `pt_male` | 5.5% / 6.7% | 9.5% / 7.5% | 0.0% / 0.0% | 2.13 / 2.07 |
| `h_caf_nlm` | `nl_male` | 5.6% / 4.7% | 8.5% / 7.5% | 0.0% / 0.0% | 2.25 / 2.04 |
| `h_def_arm` | `ar_male` | 5.6% / 2.8% | 8.9% / 7.8% | 0.0% / 0.0% | 1.98 / 2.34 |
| `h_def_frm` | `fr_male` | 5.6% / 0.0% | 9.0% / 2.9% | 0.0% / 0.0% | 2.48 / 2.63 |
| `h_itf_itm` | `it_male` | 5.6% / 7.0% | 9.2% / 9.6% | 0.0% / 0.0% | 2.75 / 2.35 |
| `h_frm_itm` | `it_male` | 5.8% / 7.0% | 24.7% / 9.6% | 3.3% / 0.0% | 2.46 / 2.35 |
| `h_nef_itm` | `it_male` | 5.8% / 7.0% | 9.2% / 9.6% | 0.0% / 0.0% | 2.45 / 2.35 |
| `h_nem_itm` | `it_male` | 5.8% / 7.0% | 8.7% / 9.6% | 0.0% / 0.0% | 2.49 / 2.35 |
| `h_nlm_arm` | `ar_male` | 5.8% / 2.8% | 7.9% / 7.8% | 0.0% / 0.0% | 2.26 / 2.34 |
| `h_ptf_chf` | `cheerful_female` | 5.8% / 5.3% | 9.3% / 7.3% | 0.0% / 0.0% | 1.41 / 1.61 |
| `h_frm_cam` | `casual_male` | 5.8% / 9.1% | 24.2% / 17.7% | 10.0% / 0.0% | 1.95 / 2.06 |
| `h_cam_frm` | `fr_male` | 6.0% / 0.0% | 8.9% / 2.9% | 0.0% / 0.0% | 2.39 / 2.63 |
| `h_nlm_hif` | `hi_female` | 6.0% / 5.0% | 9.2% / 6.3% | 0.0% / 0.0% | 2.03 / 2.06 |
| `h_dem_esf` | `es_female` | 6.0% / 6.2% | 10.8% / 11.4% | 0.0% / 0.0% | 2.08 / 2.03 |
| `h_itf_esf` | `es_female` | 6.0% / 6.2% | 9.8% / 11.4% | 0.0% / 0.0% | 2.39 / 2.03 |
| `h_nef_ptm` | `pt_male` | 6.0% / 6.7% | 8.5% / 7.5% | 0.0% / 0.0% | 2.16 / 2.07 |
| `h_nlm_chf` | `cheerful_female` | 6.1% / 5.3% | 10.6% / 7.3% | 0.0% / 0.0% | 1.46 / 1.61 |
| `h_frf_ptf` | `pt_female` | 6.2% / 7.6% | 17.2% / 10.9% | 6.7% / 0.0% | 2.25 / 2.15 |
| `h_itm_ptm` | `pt_male` | 6.2% / 6.7% | 9.7% / 7.5% | 0.0% / 0.0% | 2.19 / 2.07 |
| `h_ptf_dem` | `de_male` | 6.2% / 6.7% | 9.4% / 14.0% | 0.0% / 0.0% | 2.34 / 2.40 |
| `h_caf_def` | `de_female` | 6.2% / 5.4% | 12.2% / 10.1% | 0.0% / 0.0% | 2.23 / 2.43 |
| `h_hif_ptf` | `pt_female` | 6.3% / 7.6% | 16.7% / 10.9% | 0.0% / 0.0% | 2.11 / 2.15 |
| `x_nlf_frf_ptm` | `nl_female` | 6.3% / 8.0% | 15.7% / 9.3% | 0.0% / 0.0% | 2.43 / 2.34 |
| `h_him_nlm` | `nl_male` | 6.3% / 4.7% | 32.2% / 7.5% | 3.3% / 0.0% | 1.82 / 2.04 |
| `h_chf_caf` | `casual_female` | 6.3% / 7.8% | 34.8% / 11.2% | 10.0% / 0.0% | 1.67 / 1.84 |
| `h_def_frf` | `fr_female` | 6.3% / 0.0% | 7.9% / 4.9% | 0.0% / 0.0% | 2.46 / 2.86 |
| `h_nlm_him` | `hi_male` | 6.4% / 6.2% | 11.1% / 10.5% | 0.0% / 0.0% | 1.43 / 1.77 |
| `h_nem_frm` | `fr_male` | 6.5% / 0.0% | 9.3% / 2.9% | 0.0% / 0.0% | 2.62 / 2.63 |
| `x_nlf_him_chf_def_frf` | `nl_female` | 6.5% / 8.0% | 18.2% / 9.3% | 0.0% / 0.0% | 2.25 / 2.34 |
| `h_esm_arm` | `ar_male` | 6.5% / 2.8% | 10.4% / 7.8% | 0.0% / 0.0% | 2.12 / 2.34 |
| `x_arm_nlf_chf_esf_nlm` | `ar_male` | 6.6% / 2.8% | 23.4% / 7.8% | 6.7% / 0.0% | 2.47 / 2.34 |
| `h_def_hif` | `hi_female` | 6.6% / 5.0% | 9.7% / 6.3% | 0.0% / 0.0% | 1.79 / 2.06 |
| `h_nlm_esf` | `es_female` | 6.6% / 6.2% | 8.3% / 11.4% | 0.0% / 0.0% | 2.12 / 2.03 |
| `x_him_ptf_esf` | `hi_male` | 6.6% / 6.2% | 9.3% / 10.5% | 0.0% / 0.0% | 1.61 / 1.77 |
| `h_esf_nlm` | `nl_male` | 6.6% / 4.7% | 10.0% / 7.5% | 0.0% / 0.0% | 2.14 / 2.04 |
| `h_chf_frf` | `fr_female` | 6.6% / 0.0% | 10.5% / 4.9% | 0.0% / 0.0% | 2.51 / 2.86 |
| `h_arm_frm` | `fr_male` | 6.7% / 0.0% | 48.1% / 2.9% | 6.7% / 0.0% | 2.20 / 2.63 |
| `h_chf_hif` | `hi_female` | 6.7% / 5.0% | 9.8% / 6.3% | 0.0% / 0.0% | 2.00 / 2.06 |
| `h_dem_him` | `hi_male` | 6.7% / 6.2% | 11.4% / 10.5% | 0.0% / 0.0% | 1.51 / 1.77 |
| `h_esm_frf` | `fr_female` | 6.7% / 0.0% | 12.7% / 4.9% | 0.0% / 0.0% | 2.39 / 2.86 |
| `h_frf_nlf` | `nl_female` | 6.7% / 8.0% | 26.3% / 9.3% | 3.3% / 0.0% | 2.44 / 2.34 |
| `h_itm_him` | `hi_male` | 6.7% / 6.2% | 13.3% / 10.5% | 3.3% / 0.0% | 1.47 / 1.77 |
| `h_ptf_esm` | `es_male` | 6.7% / 5.9% | 27.2% / 10.6% | 3.3% / 0.0% | 1.86 / 2.15 |
| `h_ptf_hif` | `hi_female` | 6.7% / 5.0% | 10.3% / 6.3% | 0.0% / 0.0% | 1.95 / 2.06 |
| `h_nem_ptm` | `pt_male` | 6.8% / 6.7% | 9.2% / 7.5% | 0.0% / 0.0% | 2.17 / 2.07 |
| `h_itf_esm` | `es_male` | 7.0% / 5.9% | 12.1% / 10.6% | 0.0% / 0.0% | 2.37 / 2.15 |
| `h_nef_cam` | `casual_male` | 7.0% / 9.1% | 9.7% / 17.7% | 0.0% / 0.0% | 1.96 / 2.06 |
| `h_ptm_nlf` | `nl_female` | 7.0% / 8.0% | 17.7% / 9.3% | 0.0% / 0.0% | 2.08 / 2.34 |
| `h_hif_frf` | `fr_female` | 7.1% / 0.0% | 26.2% / 4.9% | 6.7% / 0.0% | 2.56 / 2.86 |
| `h_nem_nlf` | `nl_female` | 7.2% / 8.0% | 11.2% / 9.3% | 0.0% / 0.0% | 2.51 / 2.34 |
| `h_dem_cam` | `casual_male` | 7.2% / 9.1% | 13.6% / 17.7% | 0.0% / 0.0% | 2.12 / 2.06 |
| `h_hif_itm` | `it_male` | 7.2% / 7.0% | 16.7% / 9.6% | 0.0% / 0.0% | 2.21 / 2.35 |
| `h_nem_esf` | `es_female` | 7.2% / 6.2% | 10.8% / 11.4% | 0.0% / 0.0% | 2.26 / 2.03 |
| `h_def_ptm` | `pt_male` | 7.2% / 6.7% | 10.7% / 7.5% | 0.0% / 0.0% | 2.04 / 2.07 |
| `h_dem_chf` | `cheerful_female` | 7.2% / 5.3% | 10.5% / 7.3% | 0.0% / 0.0% | 1.56 / 1.61 |
| `h_hif_esm` | `es_male` | 7.2% / 5.9% | 19.5% / 10.6% | 0.0% / 0.0% | 2.38 / 2.15 |
| `h_him_esf` | `es_female` | 7.2% / 6.2% | 38.5% / 11.4% | 6.7% / 0.0% | 2.06 / 2.03 |
| `h_him_frm` | `fr_male` | 7.2% / 0.0% | 16.0% / 2.9% | 0.0% / 0.0% | 2.01 / 2.63 |
| `x_arm_caf_ptf_esf_frf` | `ar_male` | 7.2% / 2.8% | 8.5% / 7.8% | 0.0% / 0.0% | 2.61 / 2.34 |
| `x_frm_him_itm_dem` | `fr_male` | 7.2% / 0.0% | 13.9% / 2.9% | 0.0% / 0.0% | 2.33 / 2.63 |
| `h_esf_arm` | `ar_male` | 7.3% / 2.8% | 8.8% / 7.8% | 0.0% / 0.0% | 2.12 / 2.34 |
| `x_him_itf_frf_def` | `hi_male` | 7.3% / 6.2% | 25.0% / 10.5% | 3.3% / 0.0% | 1.86 / 1.77 |
| `h_esm_frm` | `fr_male` | 7.3% / 0.0% | 10.2% / 2.9% | 0.0% / 0.0% | 2.35 / 2.63 |
| `x_chf_frm_nlm` | `cheerful_female` | 7.3% / 5.3% | 34.0% / 7.3% | 6.7% / 0.0% | 1.42 / 1.61 |
| `h_chf_him` | `hi_male` | 7.3% / 6.2% | 15.8% / 10.5% | 0.0% / 0.0% | 1.55 / 1.77 |
| `h_chf_nlm` | `nl_male` | 7.3% / 4.7% | 23.7% / 7.5% | 0.0% / 0.0% | 2.01 / 2.04 |
| `h_dem_itf` | `it_female` | 7.3% / 3.8% | 17.3% / 6.2% | 0.0% / 0.0% | 1.70 / 2.19 |
| `h_nlf_hif` | `hi_female` | 7.3% / 5.0% | 10.3% / 6.3% | 0.0% / 0.0% | 2.07 / 2.06 |
| `h_caf_itm` | `it_male` | 7.4% / 7.0% | 10.4% / 9.6% | 0.0% / 0.0% | 2.54 / 2.35 |
| `h_def_him` | `hi_male` | 7.4% / 6.2% | 10.4% / 10.5% | 0.0% / 0.0% | 1.53 / 1.77 |
| `h_dem_nlf` | `nl_female` | 7.4% / 8.0% | 7.8% / 9.3% | 0.0% / 0.0% | 2.52 / 2.34 |
| `h_ptm_esm` | `es_male` | 7.4% / 5.9% | 14.5% / 10.6% | 3.3% / 0.0% | 1.80 / 2.15 |
| `h_hif_chf` | `cheerful_female` | 7.5% / 5.3% | 32.5% / 7.3% | 3.3% / 0.0% | 1.42 / 1.61 |
| `h_nlf_itf` | `it_female` | 7.5% / 3.8% | 25.8% / 6.2% | 6.7% / 0.0% | 1.71 / 2.19 |
| `x_him_esm_frf_dem_itm` | `hi_male` | 7.5% / 6.2% | 12.8% / 10.5% | 0.0% / 0.0% | 1.78 / 1.77 |
| `h_cam_hif` | `hi_female` | 7.6% / 5.0% | 13.0% / 6.3% | 0.0% / 0.0% | 2.00 / 2.06 |
| `h_arm_ptm` | `pt_male` | 7.6% / 6.7% | 32.1% / 7.5% | 10.0% / 0.0% | 2.19 / 2.07 |
| `h_hif_itf` | `it_female` | 7.6% / 3.8% | 29.1% / 6.2% | 6.7% / 0.0% | 1.76 / 2.19 |
| `h_itf_nem` | `neutral_male` | 7.6% / 4.9% | 12.0% / 7.7% | 0.0% / 0.0% | 2.12 / 2.07 |
| `h_itm_esm` | `es_male` | 7.6% / 5.9% | 23.0% / 10.6% | 6.7% / 0.0% | 2.10 / 2.15 |
| `h_nef_esf` | `es_female` | 7.6% / 6.2% | 11.9% / 11.4% | 0.0% / 0.0% | 2.18 / 2.03 |
| `x_esf_ptf_esm` | `es_female` | 7.6% / 6.2% | 12.6% / 11.4% | 0.0% / 0.0% | 2.05 / 2.03 |
| `h_dem_ptf` | `pt_female` | 7.7% / 7.6% | 15.7% / 10.9% | 0.0% / 0.0% | 1.97 / 2.15 |
| `h_esm_def` | `de_female` | 7.7% / 5.4% | 10.5% / 10.1% | 0.0% / 0.0% | 2.31 / 2.43 |
| `h_him_def` | `de_female` | 7.7% / 5.4% | 17.3% / 10.1% | 0.0% / 0.0% | 2.08 / 2.43 |
| `x_ptf_itm_caf_itf` | `pt_female` | 7.7% / 7.6% | 21.0% / 10.9% | 0.0% / 0.0% | 2.13 / 2.15 |
| `h_arm_nlm` | `nl_male` | 7.7% / 4.7% | 34.5% / 7.5% | 6.7% / 0.0% | 2.17 / 2.04 |
| `x_itf_him_nlm_def_chf` | `it_female` | 7.7% / 3.8% | 16.4% / 6.2% | 3.3% / 0.0% | 2.12 / 2.19 |
| `h_cam_esf` | `es_female` | 7.8% / 6.2% | 9.9% / 11.4% | 0.0% / 0.0% | 2.30 / 2.03 |
| `h_ptf_frf` | `fr_female` | 7.8% / 0.0% | 9.8% / 4.9% | 0.0% / 0.0% | 2.37 / 2.86 |
| `h_nem_him` | `hi_male` | 7.8% / 6.2% | 15.0% / 10.5% | 3.3% / 0.0% | 1.60 / 1.77 |
| `h_esf_itf` | `it_female` | 7.8% / 3.8% | 12.9% / 6.2% | 0.0% / 0.0% | 1.76 / 2.19 |
| `x_caf_chf_def_esm` | `casual_female` | 7.8% / 7.8% | 10.7% / 11.2% | 0.0% / 0.0% | 1.99 / 1.84 |
| `h_dem_frf` | `fr_female` | 7.9% / 0.0% | 9.3% / 4.9% | 0.0% / 0.0% | 2.49 / 2.86 |
| `h_itf_cam` | `casual_male` | 7.9% / 9.1% | 13.3% / 17.7% | 0.0% / 0.0% | 2.37 / 2.06 |
| `h_frm_nef` | `neutral_female` | 8.0% / 6.0% | 38.5% / 10.2% | 13.3% / 0.0% | 1.62 / 1.64 |
| `h_nef_nlf` | `nl_female` | 8.0% / 8.0% | 11.4% / 9.3% | 0.0% / 0.0% | 2.57 / 2.34 |
| `h_nlm_ptm` | `pt_male` | 8.0% / 6.7% | 15.3% / 7.5% | 3.3% / 0.0% | 1.67 / 2.07 |
| `x_nlm_arm_nef_cam` | `nl_male` | 8.0% / 4.7% | 14.4% / 7.5% | 3.3% / 0.0% | 2.33 / 2.04 |
| `x_ptf_frf_nef` | `pt_female` | 8.0% / 7.6% | 8.0% / 10.9% | 0.0% / 0.0% | 2.44 / 2.15 |
| `h_itf_ptf` | `pt_female` | 8.0% / 7.6% | 19.1% / 10.9% | 6.7% / 0.0% | 2.29 / 2.15 |
| `h_esf_him` | `hi_male` | 8.1% / 6.2% | 13.3% / 10.5% | 0.0% / 0.0% | 1.59 / 1.77 |
| `h_cam_nlm` | `nl_male` | 8.1% / 4.7% | 12.9% / 7.5% | 0.0% / 0.0% | 2.09 / 2.04 |
| `h_hif_ptm` | `pt_male` | 8.1% / 6.7% | 19.3% / 7.5% | 3.3% / 0.0% | 2.05 / 2.07 |
| `h_nlf_him` | `hi_male` | 8.2% / 6.2% | 8.7% / 10.5% | 0.0% / 0.0% | 1.57 / 1.77 |
| `h_esm_nlm` | `nl_male` | 8.2% / 4.7% | 8.5% / 7.5% | 0.0% / 0.0% | 2.10 / 2.04 |
| `h_nef_dem` | `de_male` | 8.2% / 6.7% | 11.3% / 14.0% | 0.0% / 0.0% | 2.46 / 2.40 |
| `h_nem_cam` | `casual_male` | 8.2% / 9.1% | 13.1% / 17.7% | 0.0% / 0.0% | 2.16 / 2.06 |
| `x_caf_arm_esf_dem` | `casual_female` | 8.3% / 7.8% | 21.0% / 11.2% | 3.3% / 0.0% | 1.93 / 1.84 |
| `x_chf_ptm_nlm_nem_nlf` | `cheerful_female` | 8.3% / 5.3% | 9.1% / 7.3% | 0.0% / 0.0% | 1.58 / 1.61 |
| `h_hif_nem` | `neutral_male` | 8.4% / 4.9% | 37.8% / 7.7% | 3.3% / 0.0% | 1.79 / 2.07 |
| `h_ptf_itf` | `it_female` | 8.4% / 3.8% | 10.7% / 6.2% | 0.0% / 0.0% | 1.90 / 2.19 |
| `h_itm_frm` | `fr_male` | 8.4% / 0.0% | 10.0% / 2.9% | 0.0% / 0.0% | 2.30 / 2.63 |
| `h_arm_caf` | `casual_female` | 8.5% / 7.8% | 54.2% / 11.2% | 6.7% / 0.0% | 1.41 / 1.84 |
| `h_cam_itf` | `it_female` | 8.5% / 3.8% | 33.6% / 6.2% | 3.3% / 0.0% | 1.81 / 2.19 |
| `h_him_nem` | `neutral_male` | 8.5% / 4.9% | 42.4% / 7.7% | 6.7% / 0.0% | 1.81 / 2.07 |
| `h_nef_hif` | `hi_female` | 8.5% / 5.0% | 11.5% / 6.3% | 0.0% / 0.0% | 2.20 / 2.06 |
| `h_arm_chf` | `cheerful_female` | 8.6% / 5.3% | 27.6% / 7.3% | 16.7% / 0.0% | 1.62 / 1.61 |
| `h_esm_hif` | `hi_female` | 8.6% / 5.0% | 11.2% / 6.3% | 0.0% / 0.0% | 2.14 / 2.06 |
| `h_him_frf` | `fr_female` | 8.6% / 0.0% | 57.1% / 4.9% | 10.0% / 0.0% | 2.13 / 2.86 |
| `h_nlm_dem` | `de_male` | 8.6% / 6.7% | 23.6% / 14.0% | 6.7% / 0.0% | 1.81 / 2.40 |
| `h_cam_itm` | `it_male` | 8.7% / 7.0% | 23.0% / 9.6% | 3.3% / 0.0% | 2.04 / 2.35 |
| `h_esm_nlf` | `nl_female` | 8.7% / 8.0% | 11.7% / 9.3% | 0.0% / 0.0% | 2.23 / 2.34 |
| `h_ptf_him` | `hi_male` | 8.7% / 6.2% | 10.4% / 10.5% | 0.0% / 0.0% | 1.44 / 1.77 |
| `h_caf_nem` | `neutral_male` | 8.8% / 4.9% | 16.5% / 7.7% | 0.0% / 0.0% | 1.99 / 2.07 |
| `h_cam_ptm` | `pt_male` | 8.8% / 6.7% | 9.5% / 7.5% | 0.0% / 0.0% | 2.23 / 2.07 |
| `h_def_itf` | `it_female` | 8.8% / 3.8% | 39.8% / 6.2% | 10.0% / 0.0% | 1.79 / 2.19 |
| `h_nlm_itf` | `it_female` | 8.8% / 3.8% | 15.6% / 6.2% | 0.0% / 0.0% | 1.73 / 2.19 |
| `h_cam_nlf` | `nl_female` | 8.8% / 8.0% | 14.4% / 9.3% | 0.0% / 0.0% | 2.51 / 2.34 |
| `h_frm_nem` | `neutral_male` | 8.9% / 4.9% | 35.5% / 7.7% | 13.3% / 0.0% | 1.96 / 2.07 |
| `h_arm_nlf` | `nl_female` | 9.1% / 8.0% | 46.0% / 9.3% | 10.0% / 0.0% | 2.42 / 2.34 |
| `h_frf_itf` | `it_female` | 9.1% / 3.8% | 42.4% / 6.2% | 6.7% / 0.0% | 1.63 / 2.19 |
| `h_hif_caf` | `casual_female` | 9.1% / 7.8% | 69.4% / 11.2% | 20.0% / 0.0% | 1.76 / 1.84 |
| `h_nef_caf` | `casual_female` | 9.1% / 7.8% | 13.0% / 11.2% | 0.0% / 0.0% | 1.84 / 1.84 |
| `h_nem_esm` | `es_male` | 9.1% / 5.9% | 19.9% / 10.6% | 0.0% / 0.0% | 2.30 / 2.15 |
| `h_caf_ptf` | `pt_female` | 9.2% / 7.6% | 14.2% / 10.9% | 0.0% / 0.0% | 2.31 / 2.15 |
| `h_him_ptf` | `pt_female` | 9.3% / 7.6% | 19.5% / 10.9% | 0.0% / 0.0% | 1.97 / 2.15 |
| `h_itm_frf` | `fr_female` | 9.3% / 0.0% | 12.5% / 4.9% | 0.0% / 0.0% | 2.39 / 2.86 |
| `h_nlf_dem` | `de_male` | 9.3% / 6.7% | 15.2% / 14.0% | 0.0% / 0.0% | 1.89 / 2.40 |
| `h_ptm_him` | `hi_male` | 9.3% / 6.2% | 11.1% / 10.5% | 0.0% / 0.0% | 1.45 / 1.77 |
| `x_nem_him_cam` | `neutral_male` | 9.3% / 4.9% | 18.1% / 7.7% | 3.3% / 0.0% | 1.99 / 2.07 |
| `h_itm_def` | `de_female` | 9.4% / 5.4% | 11.8% / 10.1% | 0.0% / 0.0% | 2.26 / 2.43 |
| `h_itm_hif` | `hi_female` | 9.4% / 5.0% | 10.4% / 6.3% | 0.0% / 0.0% | 1.90 / 2.06 |
| `x_chf_nem_esf_caf` | `cheerful_female` | 9.4% / 5.3% | 16.3% / 7.3% | 0.0% / 0.0% | 1.51 / 1.61 |
| `h_chf_nlf` | `nl_female` | 9.5% / 8.0% | 20.6% / 9.3% | 0.0% / 0.0% | 2.19 / 2.34 |
| `h_esf_hif` | `hi_female` | 9.5% / 5.0% | 14.1% / 6.3% | 0.0% / 0.0% | 2.05 / 2.06 |
| `x_def_ptm_caf` | `de_female` | 9.5% / 5.4% | 10.8% / 10.1% | 0.0% / 0.0% | 2.41 / 2.43 |
| `h_caf_nlf` | `nl_female` | 9.5% / 8.0% | 12.9% / 9.3% | 3.3% / 0.0% | 2.44 / 2.34 |
| `h_arm_dem` | `de_male` | 9.6% / 6.7% | 70.3% / 14.0% | 6.7% / 0.0% | 2.22 / 2.40 |
| `h_esm_esf` | `es_female` | 9.8% / 6.2% | 14.0% / 11.4% | 0.0% / 0.0% | 2.00 / 2.03 |
| `h_frf_nef` | `neutral_female` | 9.8% / 6.0% | 25.0% / 10.2% | 6.7% / 0.0% | 1.63 / 1.64 |
| `h_nlf_itm` | `it_male` | 9.8% / 7.0% | 12.9% / 9.6% | 0.0% / 0.0% | 2.06 / 2.35 |
| `h_esm_ptf` | `pt_female` | 9.9% / 7.6% | 14.3% / 10.9% | 0.0% / 0.0% | 2.30 / 2.15 |
| `h_hif_def` | `de_female` | 9.9% / 5.4% | 30.5% / 10.1% | 10.0% / 0.0% | 2.17 / 2.43 |
| `h_cam_him` | `hi_male` | 9.9% / 6.2% | 18.3% / 10.5% | 0.0% / 0.0% | 1.72 / 1.77 |
| `h_caf_cam` | `casual_male` | 9.9% / 9.1% | 41.0% / 17.7% | 0.0% / 0.0% | 1.80 / 2.06 |
| `h_nem_dem` | `de_male` | 9.9% / 6.7% | 17.0% / 14.0% | 0.0% / 0.0% | 2.56 / 2.40 |
| `h_him_chf` | `cheerful_female` | 10.0% / 5.3% | 21.5% / 7.3% | 6.7% / 0.0% | 1.50 / 1.61 |
| `h_him_itm` | `it_male` | 10.0% / 7.0% | 51.1% / 9.6% | 6.7% / 0.0% | 2.11 / 2.35 |
| `h_cam_esm` | `es_male` | 10.0% / 5.9% | 35.0% / 10.6% | 10.0% / 0.0% | 2.24 / 2.15 |
| `h_def_cam` | `casual_male` | 10.0% / 9.1% | 14.4% / 17.7% | 0.0% / 0.0% | 2.00 / 2.06 |
| `h_hif_dem` | `de_male` | 10.0% / 6.7% | 33.6% / 14.0% | 0.0% / 0.0% | 2.14 / 2.40 |
| `h_him_itf` | `it_female` | 10.0% / 3.8% | 11.3% / 6.2% | 0.0% / 0.0% | 1.70 / 2.19 |
| `h_def_chf` | `cheerful_female` | 10.1% / 5.3% | 11.7% / 7.3% | 0.0% / 0.0% | 1.55 / 1.61 |
| `h_nlf_ptf` | `pt_female` | 10.1% / 7.6% | 27.5% / 10.9% | 3.3% / 0.0% | 1.75 / 2.15 |
| `h_chf_nem` | `neutral_male` | 10.1% / 4.9% | 34.1% / 7.7% | 6.7% / 0.0% | 1.93 / 2.07 |
| `h_nef_him` | `hi_male` | 10.1% / 6.2% | 17.7% / 10.5% | 0.0% / 0.0% | 1.71 / 1.77 |
| `h_nlm_itm` | `it_male` | 10.1% / 7.0% | 25.4% / 9.6% | 0.0% / 0.0% | 1.93 / 2.35 |
| `h_caf_itf` | `it_female` | 10.1% / 3.8% | 13.6% / 6.2% | 0.0% / 0.0% | 1.99 / 2.19 |
| `h_nef_esm` | `es_male` | 10.1% / 5.9% | 19.3% / 10.6% | 0.0% / 0.0% | 2.54 / 2.15 |
| `h_caf_esf` | `es_female` | 10.2% / 6.2% | 13.1% / 11.4% | 0.0% / 0.0% | 2.25 / 2.03 |
| `h_nlf_esf` | `es_female` | 10.2% / 6.2% | 13.7% / 11.4% | 0.0% / 0.0% | 2.02 / 2.03 |
| `h_def_esm` | `es_male` | 10.2% / 5.9% | 45.8% / 10.6% | 6.7% / 0.0% | 2.03 / 2.15 |
| `h_arm_def` | `de_female` | 10.3% / 5.4% | 40.8% / 10.1% | 13.3% / 0.0% | 2.43 / 2.43 |
| `h_ptm_itm` | `it_male` | 10.3% / 7.0% | 68.9% / 9.6% | 6.7% / 0.0% | 1.73 / 2.35 |
| `h_esm_dem` | `de_male` | 10.3% / 6.7% | 12.2% / 14.0% | 0.0% / 0.0% | 2.33 / 2.40 |
| `h_caf_dem` | `de_male` | 10.4% / 6.7% | 14.2% / 14.0% | 0.0% / 0.0% | 2.60 / 2.40 |
| `h_chf_def` | `de_female` | 10.4% / 5.4% | 29.8% / 10.1% | 6.7% / 0.0% | 2.25 / 2.43 |
| `h_esf_dem` | `de_male` | 10.4% / 6.7% | 43.8% / 14.0% | 0.0% / 0.0% | 2.15 / 2.40 |
| `x_nef_cam_itf` | `neutral_female` | 10.4% / 6.0% | 12.1% / 10.2% | 0.0% / 0.0% | 1.57 / 1.64 |
| `h_caf_ptm` | `pt_male` | 10.5% / 6.7% | 13.2% / 7.5% | 0.0% / 0.0% | 2.45 / 2.07 |
| `h_chf_itf` | `it_female` | 10.5% / 3.8% | 16.8% / 6.2% | 0.0% / 0.0% | 1.79 / 2.19 |
| `h_ptf_cam` | `casual_male` | 10.5% / 9.1% | 15.2% / 17.7% | 0.0% / 0.0% | 1.68 / 2.06 |
| `x_nem_cam_ptf` | `neutral_male` | 10.6% / 4.9% | 15.8% / 7.7% | 0.0% / 0.0% | 1.83 / 2.07 |
| `h_esf_ptf` | `pt_female` | 10.6% / 7.6% | 26.4% / 10.9% | 3.3% / 0.0% | 2.13 / 2.15 |
| `h_esm_chf` | `cheerful_female` | 10.6% / 5.3% | 12.6% / 7.3% | 0.0% / 0.0% | 1.52 / 1.61 |
| `x_ptm_esf_nlm` | `pt_male` | 10.6% / 6.7% | 21.6% / 7.5% | 0.0% / 0.0% | 2.14 / 2.07 |
| `h_arm_esf` | `es_female` | 10.7% / 6.2% | 74.0% / 11.4% | 6.7% / 0.0% | 1.94 / 2.03 |
| `h_arm_frf` | `fr_female` | 10.7% / 0.0% | 77.1% / 4.9% | 26.7% / 0.0% | 2.44 / 2.86 |
| `h_frf_esf` | `es_female` | 10.7% / 6.2% | 88.2% / 11.4% | 16.7% / 0.0% | 2.22 / 2.03 |
| `h_esm_itf` | `it_female` | 10.8% / 3.8% | 12.0% / 6.2% | 0.0% / 0.0% | 1.89 / 2.19 |
| `h_esm_ptm` | `pt_male` | 10.8% / 6.7% | 14.8% / 7.5% | 0.0% / 0.0% | 1.91 / 2.07 |
| `h_esf_def` | `de_female` | 10.9% / 5.4% | 40.2% / 10.1% | 10.0% / 0.0% | 2.11 / 2.43 |
| `h_dem_esm` | `es_male` | 11.0% / 5.9% | 42.4% / 10.6% | 10.0% / 0.0% | 2.04 / 2.15 |
| `h_def_esf` | `es_female` | 11.0% / 6.2% | 11.6% / 11.4% | 0.0% / 0.0% | 1.99 / 2.03 |
| `h_nlf_cam` | `casual_male` | 11.0% / 9.1% | 38.3% / 17.7% | 6.7% / 0.0% | 1.62 / 2.06 |
| `h_esf_ptm` | `pt_male` | 11.1% / 6.7% | 27.2% / 7.5% | 6.7% / 0.0% | 2.03 / 2.07 |
| `h_nem_itf` | `it_female` | 11.2% / 3.8% | 26.8% / 6.2% | 3.3% / 0.0% | 1.67 / 2.19 |
| `h_itf_dem` | `de_male` | 11.3% / 6.7% | 17.4% / 14.0% | 0.0% / 0.0% | 2.79 / 2.40 |
| `h_him_dem` | `de_male` | 11.3% / 6.7% | 49.0% / 14.0% | 3.3% / 0.0% | 2.16 / 2.40 |
| `h_him_nef` | `neutral_female` | 11.3% / 6.0% | 33.9% / 10.2% | 0.0% / 0.0% | 1.50 / 1.64 |
| `h_chf_ptm` | `pt_male` | 11.4% / 6.7% | 15.3% / 7.5% | 0.0% / 0.0% | 1.88 / 2.07 |
| `h_itm_dem` | `de_male` | 11.5% / 6.7% | 14.5% / 14.0% | 0.0% / 0.0% | 2.24 / 2.40 |
| `h_itm_esf` | `es_female` | 11.5% / 6.2% | 11.0% / 11.4% | 0.0% / 0.0% | 2.08 / 2.03 |
| `x_ptm_chf_itf_esf` | `pt_male` | 11.5% / 6.7% | 21.8% / 7.5% | 3.3% / 0.0% | 2.36 / 2.07 |
| `h_nlf_def` | `de_female` | 11.5% / 5.4% | 49.1% / 10.1% | 6.7% / 0.0% | 1.88 / 2.43 |
| `h_nlm_def` | `de_female` | 11.5% / 5.4% | 36.0% / 10.1% | 6.7% / 0.0% | 1.87 / 2.43 |
| `h_nem_caf` | `casual_female` | 11.6% / 7.8% | 46.6% / 11.2% | 13.3% / 0.0% | 1.73 / 1.84 |
| `h_itm_nlf` | `nl_female` | 11.6% / 8.0% | 11.0% / 9.3% | 0.0% / 0.0% | 2.16 / 2.34 |
| `x_ptf_hif_esf` | `pt_female` | 11.7% / 7.6% | 15.8% / 10.9% | 0.0% / 0.0% | 2.44 / 2.15 |
| `h_cam_caf` | `casual_female` | 11.9% / 7.8% | 30.7% / 11.2% | 3.3% / 0.0% | 1.56 / 1.84 |
| `h_nef_nem` | `neutral_male` | 12.0% / 4.9% | 21.8% / 7.7% | 0.0% / 0.0% | 1.90 / 2.07 |
| `h_arm_esm` | `es_male` | 12.1% / 5.9% | 65.2% / 10.6% | 13.3% / 0.0% | 2.46 / 2.15 |
| `h_arm_itf` | `it_female` | 12.1% / 3.8% | 34.0% / 6.2% | 10.0% / 0.0% | 1.92 / 2.19 |
| `h_nef_ptf` | `pt_female` | 12.1% / 7.6% | 18.8% / 10.9% | 0.0% / 0.0% | 2.34 / 2.15 |
| `h_caf_nef` | `neutral_female` | 12.1% / 6.0% | 22.7% / 10.2% | 3.3% / 0.0% | 1.31 / 1.64 |
| `h_ptm_ptf` | `pt_female` | 12.1% / 7.6% | 32.4% / 10.9% | 3.3% / 0.0% | 1.73 / 2.15 |
| `h_esf_itm` | `it_male` | 12.2% / 7.0% | 23.3% / 9.6% | 3.3% / 0.0% | 2.16 / 2.35 |
| `h_nem_ptf` | `pt_female` | 12.2% / 7.6% | 32.7% / 10.9% | 6.7% / 0.0% | 2.08 / 2.15 |
| `x_nlm_hif_him_caf_nem` | `nl_male` | 12.4% / 4.7% | 31.9% / 7.5% | 13.3% / 0.0% | 2.13 / 2.04 |
| `h_def_ptf` | `pt_female` | 12.5% / 7.6% | 57.4% / 10.9% | 10.0% / 0.0% | 1.77 / 2.15 |
| `h_frm_esf` | `es_female` | 12.5% / 6.2% | 86.1% / 11.4% | 26.7% / 0.0% | 2.27 / 2.03 |
| `h_esm_nem` | `neutral_male` | 12.6% / 4.9% | 19.6% / 7.7% | 0.0% / 0.0% | 1.95 / 2.07 |
| `h_him_cam` | `casual_male` | 12.7% / 9.1% | 39.7% / 17.7% | 13.3% / 0.0% | 2.10 / 2.06 |
| `h_ptm_dem` | `de_male` | 12.9% / 6.7% | 34.6% / 14.0% | 3.3% / 0.0% | 1.70 / 2.40 |
| `h_nlm_nlf` | `nl_female` | 13.0% / 8.0% | 27.8% / 9.3% | 6.7% / 0.0% | 2.08 / 2.34 |
| `h_arm_him` | `hi_male` | 13.2% / 6.2% | 27.9% / 10.5% | 6.7% / 0.0% | 1.55 / 1.77 |
| `h_esm_him` | `hi_male` | 13.2% / 6.2% | 19.4% / 10.5% | 0.0% / 0.0% | 1.46 / 1.77 |
| `h_arm_itm` | `it_male` | 13.4% / 7.0% | 27.5% / 9.6% | 10.0% / 0.0% | 2.44 / 2.35 |
| `h_def_itm` | `it_male` | 13.4% / 7.0% | 64.3% / 9.6% | 6.7% / 0.0% | 1.83 / 2.35 |
| `x_cam_nlm_itf` | `casual_male` | 13.4% / 9.1% | 26.3% / 17.7% | 0.0% / 0.0% | 1.88 / 2.06 |
| `h_chf_dem` | `de_male` | 13.6% / 6.7% | 61.5% / 14.0% | 3.3% / 0.0% | 1.88 / 2.40 |
| `h_ptm_itf` | `it_female` | 13.6% / 3.8% | 24.7% / 6.2% | 0.0% / 0.0% | 1.60 / 2.19 |
| `h_esm_cam` | `casual_male` | 13.7% / 9.1% | 20.8% / 17.7% | 0.0% / 0.0% | 1.83 / 2.06 |
| `h_hif_esf` | `es_female` | 13.8% / 6.2% | 42.3% / 11.4% | 10.0% / 0.0% | 2.01 / 2.03 |
| `h_hif_nef` | `neutral_female` | 13.8% / 6.0% | 41.9% / 10.2% | 6.7% / 0.0% | 1.40 / 1.64 |
| `h_chf_cam` | `casual_male` | 13.8% / 9.1% | 97.5% / 17.7% | 26.7% / 0.0% | 2.01 / 2.06 |
| `h_dem_caf` | `casual_female` | 13.8% / 7.8% | 44.7% / 11.2% | 20.0% / 0.0% | 1.67 / 1.84 |
| `h_chf_ptf` | `pt_female` | 13.9% / 7.6% | 31.1% / 10.9% | 6.7% / 0.0% | 1.99 / 2.15 |
| `h_cam_ptf` | `pt_female` | 14.0% / 7.6% | 36.8% / 10.9% | 6.7% / 0.0% | 1.93 / 2.15 |
| `h_nem_nef` | `neutral_female` | 14.0% / 6.0% | 30.4% / 10.2% | 6.7% / 0.0% | 1.38 / 1.64 |
| `h_chf_itm` | `it_male` | 14.0% / 7.0% | 29.6% / 9.6% | 10.0% / 0.0% | 1.88 / 2.35 |
| `h_nlm_ptf` | `pt_female` | 14.0% / 7.6% | 23.5% / 10.9% | 0.0% / 0.0% | 1.86 / 2.15 |
| `h_arm_nem` | `neutral_male` | 14.3% / 4.9% | 35.2% / 7.7% | 0.0% / 0.0% | 1.79 / 2.07 |
| `h_cam_dem` | `de_male` | 14.3% / 6.7% | 35.6% / 14.0% | 0.0% / 0.0% | 1.88 / 2.40 |
| `h_arm_hif` | `hi_female` | 14.5% / 5.0% | 37.0% / 6.3% | 6.7% / 0.0% | 1.82 / 2.06 |
| `x_esm_hif_cam` | `es_male` | 14.5% / 5.9% | 40.1% / 10.6% | 6.7% / 0.0% | 2.62 / 2.15 |
| `h_dem_nef` | `neutral_female` | 14.6% / 6.0% | 29.5% / 10.2% | 0.0% / 0.0% | 1.34 / 1.64 |
| `h_him_ptm` | `pt_male` | 14.6% / 6.7% | 34.8% / 7.5% | 3.3% / 0.0% | 1.74 / 2.07 |
| `h_esf_nlf` | `nl_female` | 14.8% / 8.0% | 55.7% / 9.3% | 6.7% / 0.0% | 2.17 / 2.34 |
| `h_itm_cam` | `casual_male` | 14.8% / 9.1% | 18.0% / 17.7% | 0.0% / 0.0% | 2.00 / 2.06 |
| `h_chf_esm` | `es_male` | 15.0% / 5.9% | 51.8% / 10.6% | 10.0% / 0.0% | 2.04 / 2.15 |
| `h_esf_nem` | `neutral_male` | 15.6% / 4.9% | 17.8% / 7.7% | 0.0% / 0.0% | 1.78 / 2.07 |
| `x_nef_cam_ptf` | `neutral_female` | 15.8% / 6.0% | 24.3% / 10.2% | 6.7% / 0.0% | 1.54 / 1.64 |
| `h_chf_esf` | `es_female` | 16.0% / 6.2% | 63.1% / 11.4% | 10.0% / 0.0% | 2.07 / 2.03 |
| `h_nlm_nem` | `neutral_male` | 16.1% / 4.9% | 47.9% / 7.7% | 6.7% / 0.0% | 1.61 / 2.07 |
| `h_itm_nem` | `neutral_male` | 16.3% / 4.9% | 43.5% / 7.7% | 3.3% / 0.0% | 1.78 / 2.07 |
| `h_def_dem` | `de_male` | 16.4% / 6.7% | 41.7% / 14.0% | 6.7% / 0.0% | 1.87 / 2.40 |
| `h_itf_caf` | `casual_female` | 16.4% / 7.8% | 35.1% / 11.2% | 6.7% / 0.0% | 1.83 / 1.84 |
| `h_nlf_nef` | `neutral_female` | 16.4% / 6.0% | 28.2% / 10.2% | 3.3% / 0.0% | 1.43 / 1.64 |
| `h_ptm_def` | `de_female` | 16.6% / 5.4% | 48.2% / 10.1% | 3.3% / 0.0% | 1.75 / 2.43 |
| `h_hif_cam` | `casual_male` | 16.7% / 9.1% | 63.4% / 17.7% | 26.7% / 0.0% | 1.93 / 2.06 |
| `h_cam_nem` | `neutral_male` | 17.0% / 4.9% | 31.9% / 7.7% | 0.0% / 0.0% | 1.62 / 2.07 |
| `h_arm_cam` | `casual_male` | 17.3% / 9.1% | 50.2% / 17.7% | 10.0% / 0.0% | 1.71 / 2.06 |
| `h_nlf_caf` | `casual_female` | 17.5% / 7.8% | 25.9% / 11.2% | 0.0% / 0.0% | 1.51 / 1.84 |
| `h_itm_ptf` | `pt_female` | 17.6% / 7.6% | 60.2% / 10.9% | 6.7% / 0.0% | 2.09 / 2.15 |
| `h_def_nem` | `neutral_male` | 17.7% / 4.9% | 38.4% / 7.7% | 3.3% / 0.0% | 1.45 / 2.07 |
| `h_nlf_nem` | `neutral_male` | 18.0% / 4.9% | 37.8% / 7.7% | 10.0% / 0.0% | 1.79 / 2.07 |
| `h_cam_nef` | `neutral_female` | 18.3% / 6.0% | 50.7% / 10.2% | 6.7% / 0.0% | 1.15 / 1.64 |
| `h_ptm_nem` | `neutral_male` | 18.5% / 4.9% | 53.6% / 7.7% | 6.7% / 0.0% | 1.55 / 2.07 |
| `h_nlm_nef` | `neutral_female` | 18.5% / 6.0% | 29.2% / 10.2% | 3.3% / 0.0% | 1.46 / 1.64 |
| `h_itf_nef` | `neutral_female` | 19.4% / 6.0% | 29.6% / 10.2% | 3.3% / 0.0% | 1.48 / 1.64 |
| `h_esf_esm` | `es_male` | 19.6% / 5.9% | 27.2% / 10.6% | 0.0% / 0.0% | 2.18 / 2.15 |
| `h_itm_caf` | `casual_female` | 19.9% / 7.8% | 43.8% / 11.2% | 13.3% / 0.0% | 1.64 / 1.84 |
| `h_hif_him` | `hi_male` | 19.9% / 6.2% | 80.4% / 10.5% | 13.3% / 0.0% | 1.47 / 1.77 |
| `h_caf_esm` | `es_male` | 20.1% / 5.9% | 24.2% / 10.6% | 0.0% / 0.0% | 2.73 / 2.15 |
| `h_nlm_cam` | `casual_male` | 20.1% / 9.1% | 36.4% / 17.7% | 6.7% / 0.0% | 1.68 / 2.06 |
| `h_arm_nef` | `neutral_female` | 20.1% / 6.0% | 47.9% / 10.2% | 3.3% / 0.0% | 1.36 / 1.64 |
| `h_frf_cam` | `casual_male` | 20.5% / 9.1% | 33.2% / 17.7% | 26.7% / 0.0% | 1.82 / 2.06 |
| `x_dem_hif_itm` | `de_male` | 20.5% / 6.7% | 31.7% / 14.0% | 3.3% / 0.0% | 2.54 / 2.40 |
| `h_chf_nef` | `neutral_female` | 21.1% / 6.0% | 32.7% / 10.2% | 10.0% / 0.0% | 1.46 / 1.64 |
| `h_esf_cam` | `casual_male` | 21.1% / 9.1% | 42.9% / 17.7% | 3.3% / 0.0% | 1.84 / 2.06 |
| `h_him_caf` | `casual_female` | 21.2% / 7.8% | 45.4% / 11.2% | 3.3% / 0.0% | 1.55 / 1.84 |
| `x_esm_esf_itm` | `es_male` | 21.4% / 5.9% | 22.4% / 10.6% | 0.0% / 0.0% | 2.41 / 2.15 |
| `x_esm_ptm_nef_itf` | `es_male` | 21.7% / 5.9% | 45.2% / 10.6% | 6.7% / 0.0% | 2.30 / 2.15 |
| `h_ptf_caf` | `casual_female` | 22.1% / 7.8% | 51.6% / 11.2% | 10.0% / 0.0% | 1.54 / 1.84 |
| `h_ptm_caf` | `casual_female` | 22.9% / 7.8% | 63.0% / 11.2% | 10.0% / 0.0% | 1.45 / 1.84 |
| `x_cam_esf_esm_caf_itf` | `casual_male` | 23.0% / 9.1% | 45.5% / 17.7% | 13.3% / 0.0% | 2.09 / 2.06 |
| `h_esf_nef` | `neutral_female` | 23.4% / 6.0% | 50.1% / 10.2% | 10.0% / 0.0% | 1.42 / 1.64 |
| `h_def_nef` | `neutral_female` | 23.6% / 6.0% | 70.4% / 10.2% | 6.7% / 0.0% | 1.27 / 1.64 |
| `h_esm_nef` | `neutral_female` | 24.0% / 6.0% | 33.9% / 10.2% | 0.0% / 0.0% | 1.29 / 1.64 |
| `h_nlm_caf` | `casual_female` | 25.0% / 7.8% | 35.7% / 11.2% | 0.0% / 0.0% | 1.45 / 1.84 |
| `h_dem_nem` | `neutral_male` | 26.1% / 4.9% | 69.9% / 7.7% | 6.7% / 0.0% | 1.57 / 2.07 |
| `h_itm_nef` | `neutral_female` | 26.4% / 6.0% | 58.1% / 10.2% | 3.3% / 0.0% | 1.52 / 1.64 |
| `x_esm_arm_frf` | `es_male` | 27.9% / 5.9% | 35.9% / 10.6% | 0.0% / 0.0% | 2.43 / 2.15 |
| `h_esf_caf` | `casual_female` | 28.2% / 7.8% | 56.3% / 11.2% | 3.3% / 0.0% | 1.49 / 1.84 |
| `h_ptm_nef` | `neutral_female` | 29.0% / 6.0% | 42.1% / 10.2% | 0.0% / 0.0% | 1.28 / 1.64 |
| `h_def_caf` | `casual_female` | 29.3% / 7.8% | 36.6% / 11.2% | 10.0% / 0.0% | 1.48 / 1.84 |
| `h_ptm_cam` | `casual_male` | 33.1% / 9.1% | 48.6% / 17.7% | 3.3% / 0.0% | 1.56 / 2.06 |
| `h_ptf_nef` | `neutral_female` | 39.8% / 6.0% | 72.1% / 10.2% | 3.3% / 0.0% | 1.23 / 1.64 |
| `x_ptm_esf_frm_frf_dem` | `pt_male` | 40.3% / 6.7% | 47.8% / 7.5% | 21.4% / 0.0% | 2.10 / 2.07 |
| `h_esm_caf` | `casual_female` | 67.3% / 7.8% | 70.0% / 11.2% | 10.0% / 0.0% | 1.36 / 1.84 |
| `x_cam_hif_caf_nlm_frf` | `casual_male` | 93.1% / 9.1% | 120.1% / 17.7% | 28.6% / 0.0% | 1.69 / 2.06 |
| `x_nlm_def_frm_chf_nem` | `nl_male` | 95.8% / 4.7% | 126.4% / 7.5% | 21.4% / 0.0% | 0.81 / 2.04 |
| `x_ptm_def_chf_esf_nef` | `pt_male` | 97.0% / 6.7% | 132.7% / 7.5% | 50.0% / 0.0% | 0.67 / 2.07 |
| `x_itm_hif_arm_esf_nlm` | `it_male` | 98.6% / 7.0% | 129.6% / 9.6% | 28.6% / 0.0% | 0.97 / 2.35 |
| `h_dem_itm` | `it_male` | 100.0% / 7.0% | 149.9% / 9.6% | 13.3% / 0.0% | 1.12 / 2.35 |
| `h_itm_itf` | `it_female` | 100.0% / 3.8% | 177.6% / 6.2% | 3.3% / 0.0% | 0.73 / 2.19 |
| `x_caf_nem_hif_frm` | `casual_female` | 100.0% / 7.8% | 155.3% / 11.2% | 28.6% / 0.0% | 0.72 / 1.84 |
| `x_caf_nlf_nef_ptm` | `casual_female` | 100.0% / 7.8% | 116.3% / 11.2% | 0.0% / 0.0% | 0.79 / 1.84 |
| `x_caf_ptf_nlm_cam` | `casual_female` | 100.0% / 7.8% | 124.7% / 11.2% | 28.6% / 0.0% | 0.79 / 1.84 |
| `x_chf_cam_hif` | `cheerful_female` | 100.0% / 5.3% | 203.4% / 7.3% | 6.7% / 0.0% | 0.47 / 1.61 |
| `x_chf_esm_him` | `cheerful_female` | 100.0% / 5.3% | 162.4% / 7.3% | 21.4% / 0.0% | 0.51 / 1.61 |
| `x_chf_nem_itf_cam_arm` | `cheerful_female` | 100.0% / 5.3% | 102.6% / 7.3% | 0.0% / 0.0% | 0.89 / 1.61 |
| `x_def_chf_frf` | `de_female` | 100.0% / 5.4% | 125.6% / 10.1% | 3.3% / 0.0% | 0.78 / 2.43 |
| `x_def_dem_itf_cam_nlf` | `de_female` | 100.0% / 5.4% | 109.6% / 10.1% | 0.0% / 0.0% | 0.72 / 2.43 |
| `x_def_esm_nem_him` | `de_female` | 100.0% / 5.4% | 109.7% / 10.1% | 0.0% / 0.0% | 0.83 / 2.43 |
| `x_def_frf_hif_nlm_him` | `de_female` | 100.0% / 5.4% | 133.4% / 10.1% | 3.3% / 0.0% | 0.92 / 2.43 |
| `x_esf_him_chf_cam_arm` | `es_female` | 100.0% / 6.2% | 98.3% / 11.4% | 0.0% / 0.0% | 0.82 / 2.03 |
| `x_esm_caf_frm_dem_cam` | `es_male` | 100.0% / 5.9% | 170.3% / 10.6% | 0.0% / 0.0% | 0.12 / 2.15 |
| `x_esm_def_nlm` | `es_male` | 100.0% / 5.9% | 145.4% / 10.6% | 10.5% / 0.0% | 0.42 / 2.15 |
| `x_him_itm_hif` | `hi_male` | 100.0% / 6.2% | 134.8% / 10.5% | 0.0% / 0.0% | 0.79 / 1.77 |
| `x_itf_cam_him_chf` | `it_female` | 100.0% / 3.8% | 129.1% / 6.2% | 6.7% / 0.0% | 0.81 / 2.19 |
| `x_itf_ptf_frm_arm_def` | `it_female` | 100.0% / 3.8% | 103.7% / 6.2% | 0.0% / 0.0% | 0.90 / 2.19 |
| `x_nef_caf_itm_esf` | `neutral_female` | 100.0% / 6.0% | 100.0% / 10.2% | 0.0% / 0.0% | 0.72 / 1.64 |
| `x_nef_cam_frf_dem` | `neutral_female` | 100.0% / 6.0% | 97.4% / 10.2% | 28.6% / 0.0% | 0.73 / 1.64 |
| `x_nef_itm_him_dem_esf` | `neutral_female` | 100.0% / 6.0% | 120.5% / 10.2% | 0.0% / 0.0% | 0.16 / 1.64 |
| `x_nef_nem_esf_itm_cam` | `neutral_female` | 100.0% / 6.0% | 122.2% / 10.2% | 50.0% / 0.0% | 0.50 / 1.64 |
| `x_nef_nlf_nem_arm` | `neutral_female` | 100.0% / 6.0% | 111.0% / 10.2% | 0.0% / 0.0% | 0.87 / 1.64 |
| `x_nem_itm_caf_frm_hif` | `neutral_male` | 100.0% / 4.9% | 162.4% / 7.7% | 0.0% / 0.0% | 0.85 / 2.07 |
| `x_nem_itm_nlf_frm` | `neutral_male` | 100.0% / 4.9% | 126.7% / 7.7% | 0.0% / 0.0% | 0.85 / 2.07 |
| `x_nem_nef_nlf` | `neutral_male` | 100.0% / 4.9% | 176.9% / 7.7% | 20.0% / 0.0% | 0.44 / 2.07 |
| `x_nlf_def_frm` | `nl_female` | 100.0% / 8.0% | 131.9% / 9.3% | 3.3% / 0.0% | 0.73 / 2.34 |
| `x_nlf_nef_esf_chf_nem` | `nl_female` | 100.0% / 8.0% | 105.9% / 9.3% | 0.0% / 0.0% | 0.80 / 2.34 |
| `x_nlm_cam_def_arm_itf` | `nl_male` | 100.0% / 4.7% | 113.4% / 7.5% | 3.3% / 0.0% | 0.88 / 2.04 |
| `x_nlm_def_frm` | `nl_male` | 100.0% / 4.7% | 146.8% / 7.5% | 0.0% / 0.0% | 0.76 / 2.04 |
| `x_ptf_itm_caf_dem` | `pt_female` | 100.0% / 7.6% | 159.5% / 10.9% | 3.3% / 0.0% | 0.62 / 2.15 |
| `x_ptm_frm_him_def` | `pt_male` | 100.0% / 6.7% | 111.0% / 7.5% | 0.0% / 0.0% | 0.11 / 2.07 |
| `x_ptm_nef_dem_arm` | `pt_male` | 100.0% / 6.7% | 133.8% / 7.5% | 0.0% / 0.0% | 0.66 / 2.07 |
| `x_ptm_nlm_frm` | `pt_male` | 100.0% / 6.7% | 114.1% / 7.5% | 0.0% / 0.0% | 0.42 / 2.07 |
| `x_dem_caf_frf` | `de_male` | 108.9% / 6.7% | 198.3% / 14.0% | 0.0% / 0.0% | 0.77 / 2.40 |
| `x_frm_itf_hif_ptm_itm` | `fr_male` | 113.9% / 0.0% | 149.4% / 2.9% | 50.0% / 0.0% | 0.87 / 2.63 |
| `x_dem_def_frm_him_itf` | `de_male` | 117.8% / 6.7% | 206.3% / 14.0% | 0.0% / 0.0% | 0.55 / 2.40 |
| `x_nem_nlm_chf` | `neutral_male` | 185.8% / 4.9% | 229.8% / 7.7% | 3.3% / 0.0% | 0.47 / 2.07 |

### Runaways per voice

A voice at the top of this table degenerates more often than the others on the same sentences, which is a reason to drop it. A voice near the bottom whose mean WER is nonetheless high was tripped by the text, not by itself.

| voice | takes | runaways | ceiling | median WER | mean WER | words/s |
|---|---|---|---|---|---|---|
| `x_frm_itf_hif_ptm_itm` | 14 | 7 | 7 | 113.9% | 149.4% | 0.87 |
| `x_nef_nem_esf_itm_cam` | 14 | 7 | 8 | 100.0% | 122.2% | 0.50 |
| `x_ptm_def_chf_esf_nef` | 14 | 7 | 6 | 97.0% | 132.7% | 0.67 |
| `h_arm_chf` | 30 | 5 | 3 | 8.6% | 27.6% | 1.62 |
| `h_frf_esf` | 30 | 5 | 4 | 10.7% | 88.2% | 2.22 |
| `h_frf_ptm` | 30 | 5 | 3 | 1.8% | 33.0% | 2.15 |
| `h_arm_def` | 30 | 4 | 1 | 10.3% | 40.8% | 2.43 |
| `h_arm_esm` | 30 | 4 | 3 | 12.1% | 65.2% | 2.46 |
| `h_arm_frf` | 15 | 4 | 2 | 10.7% | 77.1% | 2.44 |
| `h_chf_cam` | 15 | 4 | 3 | 13.8% | 97.5% | 2.01 |
| `h_dem_itm` | 30 | 4 | 2 | 100.0% | 149.9% | 1.12 |
| `h_frf_cam` | 15 | 4 | 3 | 20.5% | 33.2% | 1.82 |
| `h_frf_chf` | 30 | 4 | 2 | 4.5% | 27.7% | 1.71 |
| `h_frf_def` | 30 | 4 | 3 | 5.4% | 50.4% | 2.48 |
| `h_frf_nlm` | 30 | 4 | 3 | 3.0% | 21.5% | 2.06 |
| `h_frm_nef` | 30 | 4 | 2 | 8.0% | 38.5% | 1.62 |
| `h_frm_esf` | 15 | 4 | 1 | 12.5% | 86.1% | 2.27 |
| `h_frm_nem` | 30 | 4 | 1 | 8.9% | 35.5% | 1.96 |
| `h_hif_cam` | 15 | 4 | 2 | 16.7% | 63.4% | 1.93 |
| `h_hif_him` | 30 | 4 | 4 | 19.9% | 80.4% | 1.47 |
| `h_him_cam` | 30 | 4 | 3 | 12.7% | 39.7% | 2.10 |
| `h_itm_caf` | 30 | 4 | 1 | 19.9% | 43.8% | 1.64 |
| `h_nem_caf` | 30 | 4 | 2 | 11.6% | 46.6% | 1.73 |
| `x_caf_ptf_nlm_cam` | 14 | 4 | 3 | 100.0% | 124.7% | 0.79 |
| `x_nef_cam_frf_dem` | 14 | 4 | 3 | 100.0% | 97.4% | 0.73 |
| `x_nlm_hif_him_caf_nem` | 30 | 4 | 3 | 12.4% | 31.9% | 2.13 |
| `x_cam_hif_caf_nlm_frf` | 14 | 4 | 4 | 93.1% | 120.1% | 1.69 |
| `x_caf_nem_hif_frm` | 14 | 4 | 4 | 100.0% | 155.3% | 0.72 |
| `x_itm_hif_arm_esf_nlm` | 14 | 4 | 4 | 98.6% | 129.6% | 0.97 |
| `x_cam_esf_esm_caf_itf` | 30 | 4 | 3 | 23.0% | 45.5% | 2.09 |
| `h_arm_cam` | 30 | 3 | 2 | 17.3% | 50.2% | 1.71 |
| `h_arm_itf` | 30 | 3 | 2 | 12.1% | 34.0% | 1.92 |
| `h_arm_itm` | 30 | 3 | 2 | 13.4% | 27.5% | 2.44 |
| `h_arm_nlf` | 30 | 3 | 2 | 9.1% | 46.0% | 2.42 |
| `h_arm_ptm` | 30 | 3 | 2 | 7.6% | 32.1% | 2.19 |
| `h_cam_esm` | 30 | 3 | 0 | 10.0% | 35.0% | 2.24 |
| `h_chf_caf` | 30 | 3 | 2 | 6.3% | 34.8% | 1.67 |
| `h_chf_esm` | 30 | 3 | 1 | 15.0% | 51.8% | 2.04 |
| `h_chf_esf` | 30 | 3 | 3 | 16.0% | 63.1% | 2.07 |
| `h_chf_itm` | 30 | 3 | 3 | 14.0% | 29.6% | 1.88 |
| `h_chf_nef` | 30 | 3 | 2 | 21.1% | 32.7% | 1.46 |
| `h_def_caf` | 30 | 3 | 2 | 29.3% | 36.6% | 1.48 |
| `h_def_itf` | 30 | 3 | 2 | 8.8% | 39.8% | 1.79 |
| `h_def_ptf` | 30 | 3 | 2 | 12.5% | 57.4% | 1.77 |
| `h_dem_caf` | 15 | 3 | 1 | 13.8% | 44.7% | 1.67 |
| `h_dem_esm` | 30 | 3 | 3 | 11.0% | 42.4% | 2.04 |
| `h_esf_def` | 30 | 3 | 2 | 10.9% | 40.2% | 2.11 |
| `h_esf_nef` | 30 | 3 | 3 | 23.4% | 50.1% | 1.42 |
| `h_esm_caf` | 30 | 3 | 1 | 67.3% | 70.0% | 1.36 |
| `h_frf_dem` | 30 | 3 | 2 | 4.3% | 30.1% | 2.22 |
| `h_frm_cam` | 30 | 3 | 3 | 5.8% | 24.2% | 1.95 |
| `h_frm_nlf` | 30 | 3 | 0 | 0.0% | 24.0% | 2.75 |
| `h_hif_caf` | 15 | 3 | 0 | 9.1% | 69.4% | 1.76 |
| `h_hif_def` | 30 | 3 | 0 | 9.9% | 30.5% | 2.17 |
| `h_hif_esf` | 30 | 3 | 1 | 13.8% | 42.3% | 2.01 |
| `h_hif_nlm` | 30 | 3 | 1 | 5.3% | 54.1% | 2.12 |
| `h_him_frf` | 30 | 3 | 3 | 8.6% | 57.1% | 2.13 |
| `h_nlf_nem` | 30 | 3 | 1 | 18.0% | 37.8% | 1.79 |
| `h_ptf_caf` | 30 | 3 | 3 | 22.1% | 51.6% | 1.54 |
| `h_ptm_caf` | 30 | 3 | 3 | 22.9% | 63.0% | 1.45 |
| `x_nem_nef_nlf` | 15 | 3 | 3 | 100.0% | 176.9% | 0.44 |
| `x_chf_esm_him` | 14 | 3 | 3 | 100.0% | 162.4% | 0.51 |
| `x_ptm_esf_frm_frf_dem` | 14 | 3 | 2 | 40.3% | 47.8% | 2.10 |
| `x_nlm_def_frm_chf_nem` | 14 | 3 | 3 | 95.8% | 126.4% | 0.81 |
| `h_arm_caf` | 30 | 2 | 2 | 8.5% | 54.2% | 1.41 |
| `h_arm_dem` | 30 | 2 | 1 | 9.6% | 70.3% | 2.22 |
| `h_arm_esf` | 30 | 2 | 1 | 10.7% | 74.0% | 1.94 |
| `h_arm_frm` | 30 | 2 | 0 | 6.7% | 48.1% | 2.20 |
| `h_arm_him` | 30 | 2 | 1 | 13.2% | 27.9% | 1.55 |
| `h_arm_hif` | 30 | 2 | 1 | 14.5% | 37.0% | 1.82 |
| `h_arm_nlm` | 30 | 2 | 1 | 7.7% | 34.5% | 2.17 |
| `h_cam_nef` | 30 | 2 | 2 | 18.3% | 50.7% | 1.15 |
| `h_cam_ptf` | 30 | 2 | 2 | 14.0% | 36.8% | 1.93 |
| `h_chf_def` | 30 | 2 | 1 | 10.4% | 29.8% | 2.25 |
| `h_chf_nem` | 30 | 2 | 2 | 10.1% | 34.1% | 1.93 |
| `h_chf_ptf` | 30 | 2 | 2 | 13.9% | 31.1% | 1.99 |
| `h_def_esm` | 30 | 2 | 2 | 10.2% | 45.8% | 2.03 |
| `h_def_dem` | 30 | 2 | 1 | 16.4% | 41.7% | 1.87 |
| `h_def_itm` | 30 | 2 | 2 | 13.4% | 64.3% | 1.83 |
| `h_def_nef` | 30 | 2 | 2 | 23.6% | 70.4% | 1.27 |
| `h_dem_nem` | 30 | 2 | 1 | 26.1% | 69.9% | 1.57 |
| `h_esf_nlf` | 30 | 2 | 1 | 14.8% | 55.7% | 2.17 |
| `h_esf_ptm` | 30 | 2 | 1 | 11.1% | 27.2% | 2.03 |
| `h_frf_esm` | 30 | 2 | 1 | 0.0% | 21.9% | 2.65 |
| `h_frf_itf` | 30 | 2 | 2 | 9.1% | 42.4% | 1.63 |
| `h_frf_itm` | 30 | 2 | 2 | 4.3% | 33.8% | 2.43 |
| `h_frf_nef` | 30 | 2 | 2 | 9.8% | 25.0% | 1.63 |
| `h_frf_ptf` | 30 | 2 | 2 | 6.2% | 17.2% | 2.25 |
| `h_frm_nlm` | 30 | 2 | 1 | 5.3% | 38.9% | 2.24 |
| `h_hif_frf` | 30 | 2 | 1 | 7.1% | 26.2% | 2.56 |
| `h_hif_frm` | 30 | 2 | 1 | 5.0% | 17.3% | 2.23 |
| `h_hif_itf` | 30 | 2 | 1 | 7.6% | 29.1% | 1.76 |
| `h_hif_nef` | 30 | 2 | 0 | 13.8% | 41.9% | 1.40 |
| `h_him_chf` | 30 | 2 | 0 | 10.0% | 21.5% | 1.50 |
| `h_him_esf` | 30 | 2 | 1 | 7.2% | 38.5% | 2.06 |
| `h_him_itm` | 30 | 2 | 1 | 10.0% | 51.1% | 2.11 |
| `h_him_nem` | 30 | 2 | 2 | 8.5% | 42.4% | 1.81 |
| `h_itf_caf` | 30 | 2 | 2 | 16.4% | 35.1% | 1.83 |
| `h_itf_ptf` | 30 | 2 | 2 | 8.0% | 19.1% | 2.29 |
| `h_itm_esm` | 30 | 2 | 1 | 7.6% | 23.0% | 2.10 |
| `h_itm_ptf` | 30 | 2 | 2 | 17.6% | 60.2% | 2.09 |
| `h_nem_nef` | 30 | 2 | 2 | 14.0% | 30.4% | 1.38 |
| `h_nem_ptf` | 30 | 2 | 0 | 12.2% | 32.7% | 2.08 |
| `h_nlf_cam` | 30 | 2 | 1 | 11.0% | 38.3% | 1.62 |
| `h_nlf_def` | 30 | 2 | 1 | 11.5% | 49.1% | 1.88 |
| `h_nlf_esm` | 30 | 2 | 0 | 4.9% | 28.7% | 2.01 |
| `h_nlf_itf` | 30 | 2 | 2 | 7.5% | 25.8% | 1.71 |
| `h_nlm_def` | 30 | 2 | 1 | 11.5% | 36.0% | 1.87 |
| `h_nlm_cam` | 30 | 2 | 2 | 20.1% | 36.4% | 1.68 |
| `h_nlm_dem` | 30 | 2 | 0 | 8.6% | 23.6% | 1.81 |
| `h_nlm_nlf` | 30 | 2 | 0 | 13.0% | 27.8% | 2.08 |
| `h_nlm_nem` | 30 | 2 | 2 | 16.1% | 47.9% | 1.61 |
| `h_ptm_itm` | 30 | 2 | 2 | 10.3% | 68.9% | 1.73 |
| `h_ptm_nem` | 30 | 2 | 2 | 18.5% | 53.6% | 1.55 |
| `x_esm_hif_cam` | 30 | 2 | 1 | 14.5% | 40.1% | 2.62 |
| `x_nef_cam_ptf` | 30 | 2 | 1 | 15.8% | 24.3% | 1.54 |
| `x_esm_def_nlm` | 19 | 2 | 5 | 100.0% | 145.4% | 0.42 |
| `x_chf_cam_hif` | 30 | 2 | 4 | 100.0% | 203.4% | 0.47 |
| `x_chf_frm_nlm` | 30 | 2 | 2 | 7.3% | 34.0% | 1.42 |
| `x_itf_cam_him_chf` | 30 | 2 | 2 | 100.0% | 129.1% | 0.81 |
| `x_esm_ptm_nef_itf` | 30 | 2 | 1 | 21.7% | 45.2% | 2.30 |
| `x_arm_nlf_chf_esf_nlm` | 30 | 2 | 1 | 6.6% | 23.4% | 2.47 |
| `h_arm_nef` | 30 | 1 | 1 | 20.1% | 47.9% | 1.36 |
| `h_arm_ptf` | 30 | 1 | 1 | 5.1% | 19.1% | 2.29 |
| `h_caf_nlf` | 30 | 1 | 0 | 9.5% | 12.9% | 2.44 |
| `h_caf_nef` | 30 | 1 | 1 | 12.1% | 22.7% | 1.31 |
| `h_cam_caf` | 30 | 1 | 1 | 11.9% | 30.7% | 1.56 |
| `h_cam_itf` | 30 | 1 | 1 | 8.5% | 33.6% | 1.81 |
| `h_cam_itm` | 30 | 1 | 0 | 8.7% | 23.0% | 2.04 |
| `h_chf_dem` | 30 | 1 | 1 | 13.6% | 61.5% | 1.88 |
| `h_def_nem` | 30 | 1 | 1 | 17.7% | 38.4% | 1.45 |
| `h_esf_caf` | 30 | 1 | 0 | 28.2% | 56.3% | 1.49 |
| `h_esf_cam` | 30 | 1 | 1 | 21.1% | 42.9% | 1.84 |
| `h_esf_itm` | 30 | 1 | 1 | 12.2% | 23.3% | 2.16 |
| `h_esf_ptf` | 30 | 1 | 1 | 10.6% | 26.4% | 2.13 |
| `h_frf_caf` | 30 | 1 | 0 | 4.8% | 19.5% | 1.79 |
| `h_frf_nem` | 30 | 1 | 1 | 4.9% | 25.3% | 1.92 |
| `h_frf_nlf` | 30 | 1 | 1 | 6.7% | 26.3% | 2.44 |
| `h_frm_caf` | 30 | 1 | 1 | 1.2% | 19.3% | 2.13 |
| `h_frm_def` | 30 | 1 | 1 | 1.2% | 16.5% | 2.37 |
| `h_frm_chf` | 30 | 1 | 1 | 0.0% | 20.4% | 1.55 |
| `h_frm_esm` | 30 | 1 | 0 | 2.6% | 13.4% | 2.76 |
| `h_frm_dem` | 30 | 1 | 1 | 4.8% | 24.0% | 2.37 |
| `h_frm_itm` | 30 | 1 | 1 | 5.8% | 24.7% | 2.46 |
| `h_frm_itf` | 30 | 1 | 1 | 2.6% | 21.8% | 1.99 |
| `h_frm_ptf` | 30 | 1 | 0 | 5.2% | 14.3% | 2.38 |
| `h_hif_chf` | 30 | 1 | 1 | 7.5% | 32.5% | 1.42 |
| `h_hif_nem` | 30 | 1 | 0 | 8.4% | 37.8% | 1.79 |
| `h_hif_nlf` | 30 | 1 | 0 | 5.1% | 34.3% | 2.15 |
| `h_hif_ptm` | 30 | 1 | 0 | 8.1% | 19.3% | 2.05 |
| `h_him_caf` | 30 | 1 | 0 | 21.2% | 45.4% | 1.55 |
| `h_him_esm` | 30 | 1 | 1 | 5.5% | 13.5% | 2.42 |
| `h_him_dem` | 30 | 1 | 0 | 11.3% | 49.0% | 2.16 |
| `h_him_nlm` | 30 | 1 | 0 | 6.3% | 32.2% | 1.82 |
| `h_him_nlf` | 30 | 1 | 0 | 4.8% | 12.7% | 2.07 |
| `h_him_ptm` | 30 | 1 | 0 | 14.6% | 34.8% | 1.74 |
| `h_itf_nef` | 30 | 1 | 0 | 19.4% | 29.6% | 1.48 |
| `h_itm_him` | 30 | 1 | 0 | 6.7% | 13.3% | 1.47 |
| `h_itm_nem` | 30 | 1 | 0 | 16.3% | 43.5% | 1.78 |
| `h_itm_nef` | 30 | 1 | 1 | 26.4% | 58.1% | 1.52 |
| `h_itm_itf` | 30 | 1 | 5 | 100.0% | 177.6% | 0.73 |
| `h_nem_him` | 30 | 1 | 1 | 7.8% | 15.0% | 1.60 |
| `h_nem_itf` | 30 | 1 | 1 | 11.2% | 26.8% | 1.67 |
| `h_nlf_nef` | 30 | 1 | 0 | 16.4% | 28.2% | 1.43 |
| `h_nlf_ptf` | 30 | 1 | 1 | 10.1% | 27.5% | 1.75 |
| `h_nlm_esm` | 30 | 1 | 1 | 5.4% | 17.2% | 2.11 |
| `h_nlm_nef` | 30 | 1 | 1 | 18.5% | 29.2% | 1.46 |
| `h_nlm_ptm` | 30 | 1 | 0 | 8.0% | 15.3% | 1.67 |
| `h_ptf_esm` | 30 | 1 | 0 | 6.7% | 27.2% | 1.86 |
| `h_ptf_nef` | 30 | 1 | 1 | 39.8% | 72.1% | 1.23 |
| `h_ptm_cam` | 30 | 1 | 1 | 33.1% | 48.6% | 1.56 |
| `h_ptm_def` | 30 | 1 | 0 | 16.6% | 48.2% | 1.75 |
| `h_ptm_dem` | 30 | 1 | 0 | 12.9% | 34.6% | 1.70 |
| `h_ptm_esm` | 30 | 1 | 1 | 7.4% | 14.5% | 1.80 |
| `h_ptm_ptf` | 30 | 1 | 0 | 12.1% | 32.4% | 1.73 |
| `x_nem_nlm_chf` | 30 | 1 | 8 | 185.8% | 229.8% | 0.47 |
| `x_nlf_def_frm` | 30 | 1 | 2 | 100.0% | 131.9% | 0.73 |
| `x_def_chf_frf` | 30 | 1 | 1 | 100.0% | 125.6% | 0.78 |
| `x_nem_him_cam` | 30 | 1 | 1 | 9.3% | 18.1% | 1.99 |
| `x_hif_chf_nem` | 30 | 1 | 0 | 4.7% | 9.7% | 2.23 |
| `x_dem_hif_itm` | 30 | 1 | 1 | 20.5% | 31.7% | 2.54 |
| `x_caf_arm_esf_dem` | 30 | 1 | 0 | 8.3% | 21.0% | 1.93 |
| `x_frf_cam_esm_ptf` | 30 | 1 | 0 | 0.0% | 8.2% | 2.93 |
| `x_ptm_chf_itf_esf` | 30 | 1 | 0 | 11.5% | 21.8% | 2.36 |
| `x_frf_him_nem_dem` | 30 | 1 | 1 | 1.2% | 9.5% | 2.71 |
| `x_nlm_arm_nef_cam` | 30 | 1 | 1 | 8.0% | 14.4% | 2.33 |
| `x_him_itf_frf_def` | 30 | 1 | 0 | 7.3% | 25.0% | 1.86 |
| `x_ptf_itm_caf_dem` | 30 | 1 | 1 | 100.0% | 159.5% | 0.62 |
| `x_nlm_cam_def_arm_itf` | 30 | 1 | 0 | 100.0% | 113.4% | 0.88 |
| `x_def_frf_hif_nlm_him` | 30 | 1 | 2 | 100.0% | 133.4% | 0.92 |
| `x_itf_frf_esf_caf_nlm` | 30 | 1 | 0 | 5.2% | 13.6% | 2.30 |
| `x_itf_him_nlm_def_chf` | 30 | 1 | 1 | 7.7% | 16.4% | 2.12 |
| `h_arm_nem` | 30 | 0 | 0 | 14.3% | 35.2% | 1.79 |
| `h_caf_arm` | 30 | 0 | 0 | 4.3% | 8.0% | 2.21 |
| `h_caf_cam` | 30 | 0 | 0 | 9.9% | 41.0% | 1.80 |
| `h_caf_chf` | 30 | 0 | 0 | 5.0% | 8.3% | 1.65 |
| `h_caf_def` | 30 | 0 | 0 | 6.2% | 12.2% | 2.23 |
| `h_caf_dem` | 30 | 0 | 0 | 10.4% | 14.2% | 2.60 |
| `h_caf_esm` | 30 | 0 | 0 | 20.1% | 24.2% | 2.73 |
| `h_caf_esf` | 30 | 0 | 0 | 10.2% | 13.1% | 2.25 |
| `h_caf_frf` | 30 | 0 | 0 | 3.7% | 8.6% | 2.51 |
| `h_caf_frm` | 30 | 0 | 0 | 4.7% | 9.1% | 2.40 |
| `h_caf_him` | 30 | 0 | 0 | 4.9% | 11.4% | 1.68 |
| `h_caf_hif` | 30 | 0 | 0 | 4.9% | 8.7% | 2.01 |
| `h_caf_itm` | 30 | 0 | 0 | 7.4% | 10.4% | 2.54 |
| `h_caf_itf` | 30 | 0 | 0 | 10.1% | 13.6% | 1.99 |
| `h_caf_nlm` | 30 | 0 | 0 | 5.6% | 8.5% | 2.25 |
| `h_caf_nem` | 30 | 0 | 0 | 8.8% | 16.5% | 1.99 |
| `h_caf_ptm` | 30 | 0 | 0 | 10.5% | 13.2% | 2.45 |
| `h_cam_arm` | 30 | 0 | 0 | 5.0% | 8.6% | 2.35 |
| `h_caf_ptf` | 30 | 0 | 0 | 9.2% | 14.2% | 2.31 |
| `h_cam_def` | 30 | 0 | 0 | 4.8% | 7.9% | 2.40 |
| `h_cam_dem` | 30 | 0 | 0 | 14.3% | 35.6% | 1.88 |
| `h_cam_chf` | 30 | 0 | 0 | 4.8% | 7.4% | 1.50 |
| `h_cam_esf` | 30 | 0 | 0 | 7.8% | 9.9% | 2.30 |
| `h_cam_frf` | 30 | 0 | 0 | 4.7% | 8.8% | 2.77 |
| `h_cam_frm` | 30 | 0 | 0 | 6.0% | 8.9% | 2.39 |
| `h_cam_hif` | 30 | 0 | 0 | 7.6% | 13.0% | 2.00 |
| `h_cam_him` | 30 | 0 | 0 | 9.9% | 18.3% | 1.72 |
| `h_cam_nlf` | 30 | 0 | 0 | 8.8% | 14.4% | 2.51 |
| `h_cam_nem` | 30 | 0 | 0 | 17.0% | 31.9% | 1.62 |
| `h_cam_nlm` | 30 | 0 | 0 | 8.1% | 12.9% | 2.09 |
| `h_cam_ptm` | 30 | 0 | 0 | 8.8% | 9.5% | 2.23 |
| `h_chf_arm` | 30 | 0 | 0 | 5.3% | 7.7% | 2.23 |
| `h_chf_frf` | 30 | 0 | 0 | 6.6% | 10.5% | 2.51 |
| `h_chf_frm` | 30 | 0 | 0 | 4.9% | 6.3% | 2.35 |
| `h_chf_hif` | 30 | 0 | 0 | 6.7% | 9.8% | 2.00 |
| `h_chf_him` | 30 | 0 | 0 | 7.3% | 15.8% | 1.55 |
| `h_chf_itf` | 30 | 0 | 0 | 10.5% | 16.8% | 1.79 |
| `h_chf_nlf` | 30 | 0 | 0 | 9.5% | 20.6% | 2.19 |
| `h_chf_ptm` | 30 | 0 | 0 | 11.4% | 15.3% | 1.88 |
| `h_def_arm` | 30 | 0 | 0 | 5.6% | 8.9% | 1.98 |
| `h_chf_nlm` | 30 | 0 | 0 | 7.3% | 23.7% | 2.01 |
| `h_def_cam` | 30 | 0 | 0 | 10.0% | 14.4% | 2.00 |
| `h_def_chf` | 30 | 0 | 0 | 10.1% | 11.7% | 1.55 |
| `h_def_frf` | 30 | 0 | 0 | 6.3% | 7.9% | 2.46 |
| `h_def_esf` | 30 | 0 | 0 | 11.0% | 11.6% | 1.99 |
| `h_def_frm` | 30 | 0 | 0 | 5.6% | 9.0% | 2.48 |
| `h_def_hif` | 30 | 0 | 0 | 6.6% | 9.7% | 1.79 |
| `h_def_him` | 30 | 0 | 0 | 7.4% | 10.4% | 1.53 |
| `h_def_nlf` | 30 | 0 | 0 | 5.3% | 8.6% | 2.42 |
| `h_def_nlm` | 30 | 0 | 0 | 4.2% | 5.6% | 2.18 |
| `h_def_ptm` | 30 | 0 | 0 | 7.2% | 10.7% | 2.04 |
| `h_dem_arm` | 30 | 0 | 0 | 4.8% | 7.7% | 2.15 |
| `h_dem_cam` | 30 | 0 | 0 | 7.2% | 13.6% | 2.12 |
| `h_dem_def` | 30 | 0 | 0 | 4.9% | 7.4% | 2.54 |
| `h_dem_chf` | 30 | 0 | 0 | 7.2% | 10.5% | 1.56 |
| `h_dem_esf` | 30 | 0 | 0 | 6.0% | 10.8% | 2.08 |
| `h_dem_frf` | 30 | 0 | 0 | 7.9% | 9.3% | 2.49 |
| `h_dem_frm` | 30 | 0 | 0 | 4.3% | 7.9% | 2.52 |
| `h_dem_hif` | 30 | 0 | 0 | 5.1% | 11.8% | 1.99 |
| `h_dem_him` | 30 | 0 | 0 | 6.7% | 11.4% | 1.51 |
| `h_dem_itf` | 30 | 0 | 0 | 7.3% | 17.3% | 1.70 |
| `h_dem_nef` | 30 | 0 | 0 | 14.6% | 29.5% | 1.34 |
| `h_dem_nlf` | 30 | 0 | 0 | 7.4% | 7.8% | 2.52 |
| `h_dem_nlm` | 30 | 0 | 0 | 2.7% | 5.0% | 2.07 |
| `h_dem_ptf` | 30 | 0 | 0 | 7.7% | 15.7% | 1.97 |
| `h_dem_ptm` | 30 | 0 | 0 | 4.9% | 7.9% | 2.25 |
| `h_esf_arm` | 30 | 0 | 0 | 7.3% | 8.8% | 2.12 |
| `h_esf_dem` | 30 | 0 | 0 | 10.4% | 43.8% | 2.15 |
| `h_esf_chf` | 30 | 0 | 0 | 5.3% | 8.6% | 1.43 |
| `h_esf_esm` | 30 | 0 | 0 | 19.6% | 27.2% | 2.18 |
| `h_esf_frm` | 30 | 0 | 0 | 4.7% | 7.8% | 2.54 |
| `h_esf_frf` | 30 | 0 | 0 | 5.0% | 10.2% | 2.49 |
| `h_esf_hif` | 30 | 0 | 0 | 9.5% | 14.1% | 2.05 |
| `h_esf_itf` | 30 | 0 | 0 | 7.8% | 12.9% | 1.76 |
| `h_esf_him` | 30 | 0 | 0 | 8.1% | 13.3% | 1.59 |
| `h_esf_nlm` | 30 | 0 | 0 | 6.6% | 10.0% | 2.14 |
| `h_esf_nem` | 30 | 0 | 0 | 15.6% | 17.8% | 1.78 |
| `h_esm_arm` | 30 | 0 | 0 | 6.5% | 10.4% | 2.12 |
| `h_esm_cam` | 30 | 0 | 0 | 13.7% | 20.8% | 1.83 |
| `h_esm_def` | 30 | 0 | 0 | 7.7% | 10.5% | 2.31 |
| `h_esm_dem` | 30 | 0 | 0 | 10.3% | 12.2% | 2.33 |
| `h_esm_esf` | 30 | 0 | 0 | 9.8% | 14.0% | 2.00 |
| `h_esm_chf` | 30 | 0 | 0 | 10.6% | 12.6% | 1.52 |
| `h_esm_frm` | 30 | 0 | 0 | 7.3% | 10.2% | 2.35 |
| `h_esm_frf` | 30 | 0 | 0 | 6.7% | 12.7% | 2.39 |
| `h_esm_hif` | 30 | 0 | 0 | 8.6% | 11.2% | 2.14 |
| `h_esm_him` | 30 | 0 | 0 | 13.2% | 19.4% | 1.46 |
| `h_esm_nem` | 30 | 0 | 0 | 12.6% | 19.6% | 1.95 |
| `h_esm_itm` | 30 | 0 | 0 | 5.3% | 8.0% | 2.25 |
| `h_esm_itf` | 30 | 0 | 0 | 10.8% | 12.0% | 1.89 |
| `h_esm_nef` | 30 | 0 | 0 | 24.0% | 33.9% | 1.29 |
| `h_esm_nlf` | 30 | 0 | 0 | 8.7% | 11.7% | 2.23 |
| `h_esm_ptf` | 30 | 0 | 0 | 9.9% | 14.3% | 2.30 |
| `h_esm_nlm` | 30 | 0 | 0 | 8.2% | 8.5% | 2.10 |
| `h_esm_ptm` | 30 | 0 | 0 | 10.8% | 14.8% | 1.91 |
| `h_frf_arm` | 30 | 0 | 0 | 2.7% | 3.5% | 2.46 |
| `h_frf_frm` | 30 | 0 | 0 | 0.0% | 3.2% | 2.55 |
| `h_frf_hif` | 30 | 0 | 0 | 2.6% | 5.4% | 2.31 |
| `h_frf_him` | 30 | 0 | 0 | 3.7% | 6.1% | 1.74 |
| `h_frm_arm` | 30 | 0 | 0 | 1.2% | 4.7% | 2.68 |
| `h_frm_frf` | 30 | 0 | 0 | 0.0% | 4.2% | 2.92 |
| `h_frm_hif` | 30 | 0 | 0 | 3.2% | 6.1% | 2.25 |
| `h_frm_him` | 30 | 0 | 0 | 4.7% | 8.5% | 1.70 |
| `h_frm_ptm` | 30 | 0 | 0 | 5.0% | 15.1% | 2.07 |
| `h_hif_arm` | 30 | 0 | 0 | 3.9% | 6.0% | 2.44 |
| `h_hif_esm` | 30 | 0 | 0 | 7.2% | 19.5% | 2.38 |
| `h_hif_dem` | 30 | 0 | 0 | 10.0% | 33.6% | 2.14 |
| `h_hif_itm` | 30 | 0 | 0 | 7.2% | 16.7% | 2.21 |
| `h_hif_ptf` | 30 | 0 | 0 | 6.3% | 16.7% | 2.11 |
| `h_him_arm` | 30 | 0 | 0 | 3.6% | 5.7% | 2.18 |
| `h_him_def` | 30 | 0 | 0 | 7.7% | 17.3% | 2.08 |
| `h_him_frm` | 30 | 0 | 0 | 7.2% | 16.0% | 2.01 |
| `h_him_hif` | 30 | 0 | 0 | 5.1% | 8.2% | 2.12 |
| `h_him_itf` | 30 | 0 | 0 | 10.0% | 11.3% | 1.70 |
| `h_him_nef` | 30 | 0 | 0 | 11.3% | 33.9% | 1.50 |
| `h_him_ptf` | 30 | 0 | 0 | 9.3% | 19.5% | 1.97 |
| `h_itf_arm` | 30 | 0 | 0 | 0.0% | 4.3% | 2.52 |
| `h_itf_cam` | 30 | 0 | 0 | 7.9% | 13.3% | 2.37 |
| `h_itf_dem` | 30 | 0 | 0 | 11.3% | 17.4% | 2.79 |
| `h_itf_def` | 30 | 0 | 0 | 2.6% | 6.9% | 2.65 |
| `h_itf_chf` | 30 | 0 | 0 | 3.2% | 9.2% | 1.73 |
| `h_itf_esm` | 30 | 0 | 0 | 7.0% | 12.1% | 2.37 |
| `h_itf_frf` | 30 | 0 | 0 | 2.8% | 8.6% | 2.61 |
| `h_itf_esf` | 30 | 0 | 0 | 6.0% | 9.8% | 2.39 |
| `h_itf_frm` | 30 | 0 | 0 | 0.0% | 3.3% | 2.31 |
| `h_itf_hif` | 30 | 0 | 0 | 4.4% | 7.4% | 2.09 |
| `h_itf_him` | 30 | 0 | 0 | 4.1% | 8.4% | 1.73 |
| `h_itf_itm` | 30 | 0 | 0 | 5.6% | 9.2% | 2.75 |
| `h_itf_nlf` | 30 | 0 | 0 | 3.7% | 5.2% | 2.66 |
| `h_itf_nem` | 30 | 0 | 0 | 7.6% | 12.0% | 2.12 |
| `h_itf_nlm` | 30 | 0 | 0 | 3.7% | 5.2% | 2.28 |
| `h_itf_ptm` | 30 | 0 | 0 | 4.9% | 8.1% | 2.28 |
| `h_itm_arm` | 30 | 0 | 0 | 4.8% | 8.5% | 1.99 |
| `h_itm_cam` | 30 | 0 | 0 | 14.8% | 18.0% | 2.00 |
| `h_itm_def` | 30 | 0 | 0 | 9.4% | 11.8% | 2.26 |
| `h_itm_chf` | 30 | 0 | 0 | 4.7% | 9.4% | 1.49 |
| `h_itm_dem` | 30 | 0 | 0 | 11.5% | 14.5% | 2.24 |
| `h_itm_esf` | 30 | 0 | 0 | 11.5% | 11.0% | 2.08 |
| `h_itm_frf` | 30 | 0 | 0 | 9.3% | 12.5% | 2.39 |
| `h_itm_frm` | 30 | 0 | 0 | 8.4% | 10.0% | 2.30 |
| `h_itm_hif` | 30 | 0 | 0 | 9.4% | 10.4% | 1.90 |
| `h_itm_nlf` | 30 | 0 | 0 | 11.6% | 11.0% | 2.16 |
| `h_itm_nlm` | 30 | 0 | 0 | 5.5% | 10.6% | 2.18 |
| `h_itm_ptm` | 30 | 0 | 0 | 6.2% | 9.7% | 2.19 |
| `h_nef_arm` | 30 | 0 | 0 | 4.7% | 6.2% | 2.09 |
| `h_nef_caf` | 30 | 0 | 0 | 9.1% | 13.0% | 1.84 |
| `h_nef_cam` | 30 | 0 | 0 | 7.0% | 9.7% | 1.96 |
| `h_nef_def` | 30 | 0 | 0 | 4.8% | 10.9% | 2.42 |
| `h_nef_chf` | 30 | 0 | 0 | 5.1% | 7.6% | 1.51 |
| `h_nef_dem` | 30 | 0 | 0 | 8.2% | 11.3% | 2.46 |
| `h_nef_esm` | 30 | 0 | 0 | 10.1% | 19.3% | 2.54 |
| `h_nef_frf` | 30 | 0 | 0 | 3.5% | 8.2% | 2.57 |
| `h_nef_frm` | 30 | 0 | 0 | 4.8% | 7.3% | 2.41 |
| `h_nef_esf` | 30 | 0 | 0 | 7.6% | 11.9% | 2.18 |
| `h_nef_hif` | 30 | 0 | 0 | 8.5% | 11.5% | 2.20 |
| `h_nef_itf` | 30 | 0 | 0 | 5.4% | 15.9% | 1.91 |
| `h_nef_itm` | 30 | 0 | 0 | 5.8% | 9.2% | 2.45 |
| `h_nef_him` | 30 | 0 | 0 | 10.1% | 17.7% | 1.71 |
| `h_nef_nem` | 30 | 0 | 0 | 12.0% | 21.8% | 1.90 |
| `h_nef_nlf` | 30 | 0 | 0 | 8.0% | 11.4% | 2.57 |
| `h_nef_nlm` | 30 | 0 | 0 | 3.2% | 6.1% | 2.18 |
| `h_nef_ptf` | 30 | 0 | 0 | 12.1% | 18.8% | 2.34 |
| `h_nem_arm` | 30 | 0 | 0 | 2.6% | 5.6% | 2.31 |
| `h_nef_ptm` | 30 | 0 | 0 | 6.0% | 8.5% | 2.16 |
| `h_nem_cam` | 30 | 0 | 0 | 8.2% | 13.1% | 2.16 |
| `h_nem_def` | 30 | 0 | 0 | 4.4% | 7.3% | 2.57 |
| `h_nem_dem` | 30 | 0 | 0 | 9.9% | 17.0% | 2.56 |
| `h_nem_esf` | 30 | 0 | 0 | 7.2% | 10.8% | 2.26 |
| `h_nem_chf` | 30 | 0 | 0 | 3.4% | 6.8% | 1.60 |
| `h_nem_esm` | 30 | 0 | 0 | 9.1% | 19.9% | 2.30 |
| `h_nem_frf` | 30 | 0 | 0 | 5.0% | 6.2% | 2.60 |
| `h_nem_frm` | 30 | 0 | 0 | 6.5% | 9.3% | 2.62 |
| `h_nem_hif` | 30 | 0 | 0 | 5.1% | 8.3% | 2.10 |
| `h_nem_itm` | 30 | 0 | 0 | 5.8% | 8.7% | 2.49 |
| `h_nem_nlf` | 30 | 0 | 0 | 7.2% | 11.2% | 2.51 |
| `h_nem_nlm` | 30 | 0 | 0 | 4.9% | 6.0% | 2.30 |
| `h_nem_ptm` | 30 | 0 | 0 | 6.8% | 9.2% | 2.17 |
| `h_nlf_arm` | 30 | 0 | 0 | 4.7% | 5.8% | 2.17 |
| `h_nlf_caf` | 30 | 0 | 0 | 17.5% | 25.9% | 1.51 |
| `h_nlf_chf` | 30 | 0 | 0 | 5.1% | 7.5% | 1.45 |
| `h_nlf_dem` | 30 | 0 | 0 | 9.3% | 15.2% | 1.89 |
| `h_nlf_esf` | 30 | 0 | 0 | 10.2% | 13.7% | 2.02 |
| `h_nlf_frf` | 30 | 0 | 0 | 3.8% | 7.0% | 2.44 |
| `h_nlf_frm` | 30 | 0 | 0 | 3.7% | 6.9% | 2.52 |
| `h_nlf_hif` | 30 | 0 | 0 | 7.3% | 10.3% | 2.07 |
| `h_nlf_him` | 30 | 0 | 0 | 8.2% | 8.7% | 1.57 |
| `h_nlf_itm` | 30 | 0 | 0 | 9.8% | 12.9% | 2.06 |
| `h_nlm_arm` | 30 | 0 | 0 | 5.8% | 7.9% | 2.26 |
| `h_nlf_nlm` | 30 | 0 | 0 | 4.1% | 7.0% | 2.06 |
| `h_nlf_ptm` | 30 | 0 | 0 | 4.3% | 7.4% | 2.08 |
| `h_nlm_caf` | 30 | 0 | 0 | 25.0% | 35.7% | 1.45 |
| `h_nlm_chf` | 30 | 0 | 0 | 6.1% | 10.6% | 1.46 |
| `h_nlm_esf` | 30 | 0 | 0 | 6.6% | 8.3% | 2.12 |
| `h_nlm_frf` | 30 | 0 | 0 | 4.9% | 9.8% | 2.45 |
| `h_nlm_frm` | 30 | 0 | 0 | 3.8% | 6.2% | 2.44 |
| `h_nlm_itf` | 30 | 0 | 0 | 8.8% | 15.6% | 1.73 |
| `h_nlm_hif` | 30 | 0 | 0 | 6.0% | 9.2% | 2.03 |
| `h_nlm_him` | 30 | 0 | 0 | 6.4% | 11.1% | 1.43 |
| `h_nlm_itm` | 30 | 0 | 0 | 10.1% | 25.4% | 1.93 |
| `h_nlm_ptf` | 30 | 0 | 0 | 14.0% | 23.5% | 1.86 |
| `h_ptf_arm` | 30 | 0 | 0 | 3.6% | 6.0% | 2.07 |
| `h_ptf_cam` | 30 | 0 | 0 | 10.5% | 15.2% | 1.68 |
| `h_ptf_def` | 30 | 0 | 0 | 5.1% | 9.1% | 2.20 |
| `h_ptf_dem` | 30 | 0 | 0 | 6.2% | 9.4% | 2.34 |
| `h_ptf_chf` | 30 | 0 | 0 | 5.8% | 9.3% | 1.41 |
| `h_ptf_esf` | 30 | 0 | 0 | 3.9% | 7.1% | 2.00 |
| `h_ptf_frf` | 30 | 0 | 0 | 7.8% | 9.8% | 2.37 |
| `h_ptf_frm` | 30 | 0 | 0 | 4.4% | 7.2% | 2.18 |
| `h_ptf_itm` | 30 | 0 | 0 | 4.7% | 7.0% | 2.05 |
| `h_ptf_itf` | 30 | 0 | 0 | 8.4% | 10.7% | 1.90 |
| `h_ptf_hif` | 30 | 0 | 0 | 6.7% | 10.3% | 1.95 |
| `h_ptf_him` | 30 | 0 | 0 | 8.7% | 10.4% | 1.44 |
| `h_ptf_nlf` | 30 | 0 | 0 | 3.4% | 7.6% | 2.23 |
| `h_ptf_nem` | 30 | 0 | 0 | 4.8% | 8.9% | 1.76 |
| `h_ptf_nlm` | 30 | 0 | 0 | 4.5% | 6.1% | 2.01 |
| `h_ptf_ptm` | 30 | 0 | 0 | 5.5% | 9.5% | 2.13 |
| `h_ptm_arm` | 30 | 0 | 0 | 4.8% | 8.9% | 1.85 |
| `h_ptm_chf` | 30 | 0 | 0 | 3.7% | 9.9% | 1.45 |
| `h_ptm_esf` | 30 | 0 | 0 | 3.1% | 7.4% | 1.96 |
| `h_ptm_frf` | 30 | 0 | 0 | 5.1% | 11.2% | 2.30 |
| `h_ptm_frm` | 30 | 0 | 0 | 4.9% | 8.0% | 2.14 |
| `h_ptm_hif` | 30 | 0 | 0 | 5.4% | 9.5% | 1.76 |
| `h_ptm_itf` | 30 | 0 | 0 | 13.6% | 24.7% | 1.60 |
| `h_ptm_him` | 30 | 0 | 0 | 9.3% | 11.1% | 1.45 |
| `h_ptm_nef` | 30 | 0 | 0 | 29.0% | 42.1% | 1.28 |
| `h_ptm_nlm` | 30 | 0 | 0 | 2.6% | 4.8% | 2.06 |
| `h_ptm_nlf` | 30 | 0 | 0 | 7.0% | 17.7% | 2.08 |
| `x_frf_nlf_nem` | 30 | 0 | 0 | 0.0% | 3.5% | 2.81 |
| `x_itf_itm_caf` | 30 | 0 | 0 | 4.9% | 11.6% | 2.07 |
| `x_itf_frm_nem` | 30 | 0 | 0 | 4.7% | 5.6% | 2.42 |
| `x_him_ptf_esf` | 30 | 0 | 0 | 6.6% | 9.3% | 1.61 |
| `x_nlm_def_frm` | 30 | 0 | 0 | 100.0% | 146.8% | 0.76 |
| `x_ptm_esf_nlm` | 30 | 0 | 0 | 10.6% | 21.6% | 2.14 |
| `x_frf_caf_nlm` | 30 | 0 | 0 | 0.0% | 4.7% | 2.77 |
| `x_arm_cam_itf` | 30 | 0 | 0 | 2.8% | 5.4% | 2.38 |
| `x_him_itm_hif` | 30 | 0 | 0 | 100.0% | 134.8% | 0.79 |
| `x_arm_nem_hif` | 30 | 0 | 0 | 3.5% | 5.7% | 2.40 |
| `x_esf_ptf_esm` | 30 | 0 | 0 | 7.6% | 12.6% | 2.05 |
| `x_hif_nlf_nem` | 30 | 0 | 0 | 4.9% | 6.7% | 2.25 |
| `x_frm_chf_nlm` | 30 | 0 | 0 | 4.3% | 4.6% | 2.43 |
| `x_hif_nlm_esf` | 30 | 0 | 0 | 4.1% | 8.5% | 2.06 |
| `x_hif_ptf_esm` | 30 | 0 | 0 | 3.2% | 7.2% | 2.11 |
| `x_nef_cam_itf` | 30 | 0 | 0 | 10.4% | 12.1% | 1.57 |
| `x_frm_dem_esf` | 30 | 0 | 0 | 1.2% | 4.2% | 2.29 |
| `x_def_ptm_caf` | 30 | 0 | 0 | 9.5% | 10.8% | 2.41 |
| `x_nem_cam_ptf` | 30 | 0 | 0 | 10.6% | 15.8% | 1.83 |
| `x_dem_caf_frf` | 30 | 0 | 1 | 108.9% | 198.3% | 0.77 |
| `x_cam_nlm_itf` | 30 | 0 | 0 | 13.4% | 26.3% | 1.88 |
| `x_esm_esf_itm` | 30 | 0 | 0 | 21.4% | 22.4% | 2.41 |
| `x_nlf_frf_ptm` | 30 | 0 | 0 | 6.3% | 15.7% | 2.43 |
| `x_ptf_frf_nef` | 30 | 0 | 0 | 8.0% | 8.0% | 2.44 |
| `x_ptm_nlm_frm` | 30 | 0 | 4 | 100.0% | 114.1% | 0.42 |
| `x_esm_arm_frf` | 30 | 0 | 0 | 27.9% | 35.9% | 2.43 |
| `x_ptf_hif_esf` | 30 | 0 | 0 | 11.7% | 15.8% | 2.44 |
| `x_caf_chf_def_esm` | 30 | 0 | 0 | 7.8% | 10.7% | 1.99 |
| `x_arm_chf_esf_ptf` | 30 | 0 | 0 | 2.7% | 6.5% | 2.28 |
| `x_chf_nem_esf_caf` | 30 | 0 | 0 | 9.4% | 16.3% | 1.51 |
| `x_arm_nlm_itm_chf` | 30 | 0 | 0 | 4.9% | 9.1% | 2.54 |
| `x_frm_him_itm_dem` | 30 | 0 | 0 | 7.2% | 13.9% | 2.33 |
| `x_caf_nlf_nef_ptm` | 30 | 0 | 0 | 100.0% | 116.3% | 0.79 |
| `x_hif_nlf_frf_chf` | 30 | 0 | 0 | 3.2% | 6.2% | 2.15 |
| `x_esf_caf_dem_nlm` | 30 | 0 | 0 | 5.0% | 8.5% | 1.95 |
| `x_ptm_nef_dem_arm` | 30 | 0 | 1 | 100.0% | 133.8% | 0.66 |
| `x_nem_itm_nlf_frm` | 30 | 0 | 0 | 100.0% | 126.7% | 0.85 |
| `x_hif_caf_nlm_frf` | 30 | 0 | 0 | 5.1% | 8.9% | 2.07 |
| `x_arm_esf_hif_dem` | 30 | 0 | 0 | 4.8% | 6.6% | 2.71 |
| `x_frm_itf_itm_cam` | 30 | 0 | 0 | 1.2% | 2.8% | 2.54 |
| `x_def_esm_nem_him` | 30 | 0 | 0 | 100.0% | 109.7% | 0.83 |
| `x_ptf_itm_caf_itf` | 30 | 0 | 0 | 7.7% | 21.0% | 2.13 |
| `x_nef_nlf_nem_arm` | 30 | 0 | 0 | 100.0% | 111.0% | 0.87 |
| `x_ptm_frm_him_def` | 14 | 0 | 10 | 100.0% | 111.0% | 0.11 |
| `x_nef_caf_itm_esf` | 30 | 0 | 0 | 100.0% | 100.0% | 0.72 |
| `x_frf_nef_chf_ptm_def` | 30 | 0 | 0 | 0.0% | 7.3% | 2.63 |
| `x_chf_nem_itf_cam_arm` | 30 | 0 | 0 | 100.0% | 102.6% | 0.89 |
| `x_nlf_him_chf_def_frf` | 30 | 0 | 0 | 6.5% | 18.2% | 2.25 |
| `x_arm_caf_ptf_esf_frf` | 30 | 0 | 0 | 7.2% | 8.5% | 2.61 |
| `x_itf_ptf_frm_arm_def` | 30 | 0 | 0 | 100.0% | 103.7% | 0.90 |
| `x_dem_def_frm_him_itf` | 30 | 0 | 4 | 117.8% | 206.3% | 0.55 |
| `x_nef_itm_him_dem_esf` | 14 | 0 | 7 | 100.0% | 120.5% | 0.16 |
| `x_chf_ptm_nlm_nem_nlf` | 30 | 0 | 0 | 8.3% | 9.1% | 1.58 |
| `x_hif_ptm_chf_nem_nlm` | 30 | 0 | 0 | 3.2% | 5.9% | 2.10 |
| `x_esm_caf_frm_dem_cam` | 14 | 0 | 8 | 100.0% | 170.3% | 0.12 |
| `x_nem_itm_caf_frm_hif` | 30 | 0 | 0 | 100.0% | 162.4% | 0.85 |
| `x_arm_chf_itf_nlf_frm` | 30 | 0 | 0 | 3.7% | 10.8% | 2.44 |
| `x_def_dem_itf_cam_nlf` | 30 | 0 | 0 | 100.0% | 109.6% | 0.72 |
| `x_him_esm_frf_dem_itm` | 30 | 0 | 0 | 7.5% | 12.8% | 1.78 |
| `x_nlf_nef_esf_chf_nem` | 30 | 0 | 0 | 100.0% | 105.9% | 0.80 |
| `x_esf_him_chf_cam_arm` | 30 | 0 | 0 | 100.0% | 98.3% | 0.82 |
| `ar_male` | 30 | 0 | 0 | 2.8% | 7.8% | 2.34 |
| `casual_female` | 30 | 0 | 0 | 7.8% | 11.2% | 1.84 |
| `cheerful_female` | 30 | 0 | 0 | 5.3% | 7.3% | 1.61 |
| `casual_male` | 30 | 0 | 0 | 9.1% | 17.7% | 2.06 |
| `de_female` | 30 | 0 | 0 | 5.4% | 10.1% | 2.43 |
| `de_male` | 30 | 0 | 0 | 6.7% | 14.0% | 2.40 |
| `es_female` | 30 | 0 | 0 | 6.2% | 11.4% | 2.03 |
| `es_male` | 30 | 0 | 0 | 5.9% | 10.6% | 2.15 |
| `fr_female` | 30 | 0 | 0 | 0.0% | 4.9% | 2.86 |
| `fr_male` | 30 | 0 | 0 | 0.0% | 2.9% | 2.63 |
| `hi_female` | 30 | 0 | 0 | 5.0% | 6.3% | 2.06 |
| `hi_male` | 30 | 0 | 0 | 6.2% | 10.5% | 1.77 |
| `it_female` | 30 | 0 | 0 | 3.8% | 6.2% | 2.19 |
| `it_male` | 30 | 0 | 0 | 7.0% | 9.6% | 2.35 |
| `neutral_female` | 30 | 0 | 0 | 6.0% | 10.2% | 1.64 |
| `neutral_male` | 30 | 0 | 0 | 4.9% | 7.7% | 2.07 |
| `nl_female` | 30 | 0 | 0 | 8.0% | 9.3% | 2.34 |
| `nl_male` | 30 | 0 | 0 | 4.7% | 7.5% | 2.04 |
| `pt_male` | 30 | 0 | 0 | 6.7% | 7.5% | 2.07 |
| `pt_female` | 30 | 0 | 0 | 7.6% | 10.9% | 2.15 |
