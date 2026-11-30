# GRID_fr_fr: did the retries converge

340 takes were retried at least once. A take is counted as fixed on the first attempt whose audio is under 3x the voice's own speaking rate, measured from the waveform, so the ASR has no say in it.

- **302 of 340 converged**, 38 ran out of attempts still degenerate.

- Median WER of a retried take: **161.6% -> 36.6%** between its first attempt and the one that converged.

| converged on | takes |
|---|---|
| first attempt (never broken) | 1 |
| attempt 2 | 231 |
| attempt 3 | 43 |
| attempt 4 | 17 |
| attempt 5 | 10 |
| never, budget exhausted | 38 |

## Per voice

`retried` is how many of its takes needed a second seed, `still broken` how many never came good. A voice with a high second number is failing on the sentence, not on the seed, and no amount of retrying will save it.

| voice | retried | still broken |
|---|---|---|
| `h_frf_def` | 4 | 3 |
| `h_frf_esf` | 5 | 2 |
| `h_frf_nlm` | 4 | 2 |
| `h_arm_esm` | 4 | 2 |
| `h_dem_esm` | 3 | 2 |
| `h_frf_dem` | 3 | 2 |
| `h_frf_itm` | 2 | 2 |
| `h_arm_caf` | 2 | 2 |
| `h_frm_nem` | 4 | 1 |
| `h_arm_def` | 4 | 1 |
| `h_nlf_nem` | 3 | 1 |
| `h_hif_esf` | 3 | 1 |
| `h_esf_ptm` | 2 | 1 |
| `h_frf_itf` | 2 | 1 |
| `h_frf_nef` | 2 | 1 |
| `h_frm_nlm` | 2 | 1 |
| `h_hif_frf` | 2 | 1 |
| `h_hif_itf` | 2 | 1 |
| `h_him_esf` | 2 | 1 |
| `h_def_itm` | 2 | 1 |
| `h_frf_esm` | 2 | 1 |
| `h_itm_esm` | 2 | 1 |
| `h_nlm_nem` | 2 | 1 |
| `h_arm_hif` | 2 | 1 |
| `h_frf_ptf` | 2 | 1 |
| `h_frf_nem` | 1 | 1 |
| `h_frf_nlf` | 1 | 1 |
| `h_frm_dem` | 1 | 1 |
| `h_frm_itm` | 1 | 1 |
| `h_arm_chf` | 5 | 0 |
| `h_frf_ptm` | 5 | 0 |
| `h_frf_chf` | 4 | 0 |
| `h_nem_caf` | 4 | 0 |
| `x_cam_esf_esm_caf_itf` | 4 | 0 |
| `h_dem_itm` | 4 | 0 |
| `h_frm_nef` | 4 | 0 |
| `h_itm_caf` | 4 | 0 |
| `x_nlm_hif_him_caf_nem` | 4 | 0 |
| `h_hif_him` | 4 | 0 |
| `h_him_cam` | 4 | 0 |
| `h_arm_itf` | 3 | 0 |
| `h_arm_nlf` | 3 | 0 |
| `h_cam_esm` | 3 | 0 |
| `h_cam_ptf` | 3 | 0 |
| `h_chf_caf` | 3 | 0 |
| `h_chf_esm` | 3 | 0 |
| `h_chf_esf` | 3 | 0 |
| `h_chf_nef` | 3 | 0 |
| `h_def_ptf` | 3 | 0 |
| `h_frm_cam` | 3 | 0 |
| `h_frm_nlf` | 3 | 0 |
| `h_hif_def` | 3 | 0 |
| `h_hif_nlm` | 3 | 0 |
| `h_ptf_caf` | 3 | 0 |
| `h_ptm_caf` | 3 | 0 |
| `h_def_caf` | 3 | 0 |
| `h_esf_def` | 3 | 0 |
| `h_esm_caf` | 3 | 0 |
| `h_esf_nef` | 3 | 0 |
| `h_arm_itm` | 3 | 0 |
| `h_arm_cam` | 3 | 0 |
| `h_arm_ptm` | 3 | 0 |
| `h_def_itf` | 3 | 0 |
| `h_chf_itm` | 3 | 0 |
| `h_him_frf` | 3 | 0 |
| `x_chf_cam_hif` | 2 | 0 |
| `h_arm_him` | 2 | 0 |
| `h_arm_frm` | 2 | 0 |
| `h_cam_nef` | 2 | 0 |
| `h_chf_nem` | 2 | 0 |
| `h_chf_ptf` | 2 | 0 |
| `h_def_dem` | 2 | 0 |
| `h_def_esm` | 2 | 0 |
| `h_hif_frm` | 2 | 0 |
| `h_him_nem` | 2 | 0 |
| `h_nlf_def` | 2 | 0 |
| `h_nlm_dem` | 2 | 0 |
| `h_ptm_nem` | 2 | 0 |
| `x_chf_frm_nlm` | 2 | 0 |
| `h_arm_nlm` | 2 | 0 |
| `h_hif_nef` | 2 | 0 |
| `h_nlm_nlf` | 2 | 0 |
| `x_nef_cam_ptf` | 2 | 0 |
| `x_itf_cam_him_chf` | 2 | 0 |
| `h_arm_esf` | 2 | 0 |
| `h_def_nef` | 2 | 0 |
| `h_dem_nem` | 2 | 0 |
| `h_him_chf` | 2 | 0 |
| `h_nlf_esm` | 2 | 0 |
| `h_nlf_cam` | 2 | 0 |
| `h_nlf_itf` | 2 | 0 |
| `x_esm_hif_cam` | 2 | 0 |
| `x_esm_ptm_nef_itf` | 2 | 0 |
| `h_esf_nlf` | 2 | 0 |
| `h_itm_ptf` | 2 | 0 |
| `h_nlm_def` | 2 | 0 |
| `h_ptm_itm` | 2 | 0 |
| `h_itf_caf` | 2 | 0 |
| `h_nlm_cam` | 2 | 0 |
| `x_arm_nlf_chf_esf_nlm` | 2 | 0 |
| `h_arm_dem` | 2 | 0 |
| `h_chf_def` | 2 | 0 |
| `h_nem_nef` | 2 | 0 |
| `h_nem_ptf` | 2 | 0 |
| `h_itf_ptf` | 2 | 0 |
| `h_him_itm` | 2 | 0 |
| `h_itm_itf` | 1 | 0 |
| `h_caf_nef` | 1 | 0 |
| `h_cam_itm` | 1 | 0 |
| `h_cam_itf` | 1 | 0 |
| `h_chf_dem` | 1 | 0 |
| `h_frf_caf` | 1 | 0 |
| `h_frm_esm` | 1 | 0 |
| `h_frm_caf` | 1 | 0 |
| `h_hif_chf` | 1 | 0 |
| `h_hif_nem` | 1 | 0 |
| `h_hif_nlf` | 1 | 0 |
| `h_him_ptm` | 1 | 0 |
| `h_itm_nef` | 1 | 0 |
| `h_nlf_nef` | 1 | 0 |
| `h_ptm_dem` | 1 | 0 |
| `h_ptm_esm` | 1 | 0 |
| `h_nlm_ptm` | 1 | 0 |
| `h_ptm_cam` | 1 | 0 |
| `x_nlf_def_frm` | 1 | 0 |
| `x_ptf_itm_caf_dem` | 1 | 0 |
| `x_nlm_cam_def_arm_itf` | 1 | 0 |
| `h_caf_nlf` | 1 | 0 |
| `h_def_nem` | 1 | 0 |
| `h_esf_itm` | 1 | 0 |
| `h_frm_ptf` | 1 | 0 |
| `h_him_caf` | 1 | 0 |
| `h_him_nlm` | 1 | 0 |
| `h_nlf_ptf` | 1 | 0 |
| `x_def_chf_frf` | 1 | 0 |
| `x_nem_him_cam` | 1 | 0 |
| `x_frf_cam_esm_ptf` | 1 | 0 |
| `x_nlm_arm_nef_cam` | 1 | 0 |
| `x_itf_him_nlm_def_chf` | 1 | 0 |
| `x_nem_nlm_chf` | 1 | 0 |
| `x_ptm_chf_itf_esf` | 1 | 0 |
| `x_him_itf_frf_def` | 1 | 0 |
| `x_def_frf_hif_nlm_him` | 1 | 0 |
| `h_esf_caf` | 1 | 0 |
| `h_hif_ptm` | 1 | 0 |
| `h_arm_nef` | 1 | 0 |
| `h_him_dem` | 1 | 0 |
| `h_him_esm` | 1 | 0 |
| `h_itf_nef` | 1 | 0 |
| `h_itm_him` | 1 | 0 |
| `h_nem_him` | 1 | 0 |
| `h_ptm_def` | 1 | 0 |
| `x_caf_arm_esf_dem` | 1 | 0 |
| `h_frm_def` | 1 | 0 |
| `h_frm_itf` | 1 | 0 |
| `h_him_nlf` | 1 | 0 |
| `h_nlm_nef` | 1 | 0 |
| `x_frf_him_nem_dem` | 1 | 0 |
| `x_itf_frf_esf_caf_nlm` | 1 | 0 |
| `h_itm_nem` | 1 | 0 |
| `h_cam_caf` | 1 | 0 |
| `h_frm_chf` | 1 | 0 |
| `h_nlm_esm` | 1 | 0 |
| `h_ptf_nef` | 1 | 0 |
| `h_arm_ptf` | 1 | 0 |
| `h_esf_cam` | 1 | 0 |
| `h_esf_ptf` | 1 | 0 |
| `h_nem_itf` | 1 | 0 |
| `h_ptf_esm` | 1 | 0 |
| `h_ptm_ptf` | 1 | 0 |
| `x_hif_chf_nem` | 1 | 0 |
| `x_dem_hif_itm` | 1 | 0 |

## Where the unfixable takes pile up

The 38 takes that never converged land on only **8 sentences**. Comparing what those sentences contain against the corpus they were drawn from says whether the retry budget was too small or the text is the trigger: a feature present in nearly every stuck sentence but a minority of the corpus is not luck.

| feature | stuck sentences | whole corpus |
|---|---|---|
| guillemets «» | 3/8 (38%) | 5/30 (17%) |
| nbsp / thin space | 7/8 (88%) | 9/30 (30%) |
| digits | 2/8 (25%) | 4/30 (13%) |
| parentheses | 1/8 (12%) | 2/30 (7%) |
| several sentences | 4/8 (50%) | 10/30 (33%) |

| sid | voices stuck | «» | nbsp | digits | words | text |
|---|---|---|---|---|---|---|
| `f1790` | 15 | yes | yes |  | 34 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `f1900` | 5 |  | yes |  | 28 | En réalité, ce n'est pas facile du tout à trouver, même si o… |
| `f1940` | 5 | yes | yes |  | 36 | Tout bien considéré, nous ne devrions pas être surpris si no… |
| `f1963` | 4 |  | yes |  | 36 | En repassant les vêtements humides, on peut les faire sécher… |
| `f1915` | 4 |  | yes | yes | 25 | Vous pouvez utiliser des boda-boda (moto taxi) pour vous dép… |
| `f1967` | 2 | yes | yes |  | 38 | Layton avait demandé des changements au sujet du projet de l… |
| `f1795` | 2 |  |  | yes | 37 | Depuis 1988, les urnes doivent être transparentes afin que l… |
| `f1985` | 1 |  | yes |  | 38 | Cela ressemble au ski de randonnée de type alpin, ainsi qu'à… |

## The takes that never converged

Same sentence, same voice, a different noise seed each time. These are the rows to look at if the degeneration turns out to be a property of the text rather than of the sampling.

| voice | sid | attempts | text |
|---|---|---|---|
| `h_arm_caf` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_arm_caf` | `f1795` | 5 | Depuis 1988, les urnes doivent être transparentes afin que l… |
| `h_arm_def` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_arm_esm` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_arm_esm` | `f1985` | 5 | Cela ressemble au ski de randonnée de type alpin, ainsi qu'à… |
| `h_arm_hif` | `f1795` | 5 | Depuis 1988, les urnes doivent être transparentes afin que l… |
| `h_def_itm` | `f1915` | 5 | Vous pouvez utiliser des boda-boda (moto taxi) pour vous dép… |
| `h_dem_esm` | `f1915` | 5 | Vous pouvez utiliser des boda-boda (moto taxi) pour vous dép… |
| `h_dem_esm` | `f1967` | 5 | Layton avait demandé des changements au sujet du projet de l… |
| `h_esf_ptm` | `f1915` | 5 | Vous pouvez utiliser des boda-boda (moto taxi) pour vous dép… |
| `h_frf_def` | `f1940` | 5 | Tout bien considéré, nous ne devrions pas être surpris si no… |
| `h_frf_def` | `f1963` | 5 | En repassant les vêtements humides, on peut les faire sécher… |
| `h_frf_def` | `f1967` | 5 | Layton avait demandé des changements au sujet du projet de l… |
| `h_frf_dem` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_frf_dem` | `f1940` | 5 | Tout bien considéré, nous ne devrions pas être surpris si no… |
| `h_frf_esf` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_frf_esf` | `f1963` | 5 | En repassant les vêtements humides, on peut les faire sécher… |
| `h_frf_esm` | `f1940` | 5 | Tout bien considéré, nous ne devrions pas être surpris si no… |
| `h_frf_itf` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_frf_itm` | `f1940` | 5 | Tout bien considéré, nous ne devrions pas être surpris si no… |
| `h_frf_itm` | `f1963` | 5 | En repassant les vêtements humides, on peut les faire sécher… |
| `h_frf_nef` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_frf_nem` | `f1940` | 5 | Tout bien considéré, nous ne devrions pas être surpris si no… |
| `h_frf_nlf` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_frf_nlm` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_frf_nlm` | `f1963` | 5 | En repassant les vêtements humides, on peut les faire sécher… |
| `h_frf_ptf` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_frm_dem` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_frm_itm` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_frm_nem` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_frm_nlm` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_hif_esf` | `f1900` | 5 | En réalité, ce n'est pas facile du tout à trouver, même si o… |
| `h_hif_frf` | `f1790` | 5 | Son travail est d'une telle qualité et d'un tel niveau de dé… |
| `h_hif_itf` | `f1900` | 5 | En réalité, ce n'est pas facile du tout à trouver, même si o… |
| `h_him_esf` | `f1900` | 5 | En réalité, ce n'est pas facile du tout à trouver, même si o… |
| `h_itm_esm` | `f1915` | 5 | Vous pouvez utiliser des boda-boda (moto taxi) pour vous dép… |
| `h_nlf_nem` | `f1900` | 5 | En réalité, ce n'est pas facile du tout à trouver, même si o… |
| `h_nlm_nem` | `f1900` | 5 | En réalité, ce n'est pas facile du tout à trouver, même si o… |
