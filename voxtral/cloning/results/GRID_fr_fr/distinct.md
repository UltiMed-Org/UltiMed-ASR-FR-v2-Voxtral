# GRID_fr_fr: how many different speakers

455 voices clear the WER gate (median <= 35 pct) and were embedded with ECAPA-TDNN.
**25 of them are different speakers** at cosine similarity < 0.7, walking outward from `fr_female`.

## Validation

- The 20 shipped voices against each other: mean similarity 0.22, max 0.58. These are 20 genuinely different recordings, so this is what 'different speaker' looks like on this metric.
- A hybrid against its ACOUSTIC donor: mean 0.95.
- A hybrid against its SEMANTIC donor: mean 0.22.

The last two are the test of where identity lives. The sweep's pitch correlation (+0.97 with the acoustic donor, -0.05 with the semantic one) predicts the acoustic number should be much the higher of the two.

## The selection, in the order it was picked

Each row's similarity is to the closest voice ABOVE it, so the list stays usable if you cut it anywhere: take the first N rows and you have the N most spread-out voices available.

| # | voice | kind | parents | WER | similarity to nearest kept |
|---|---|---|---|---|---|
| 1 | fr_female | base |  | 0% | 0.00 |
| 2 | x_esm_ptm_nef_itf | mixn | es_male+pt_male+neutral_female+it_female | 21% | -0.03 |
| 3 | x_nlm_hif_him_caf_nem | mixn | nl_male+hi_female+hi_male+casual_female+neutral_male | 12% | 0.09 |
| 4 | h_def_ptm | hybrid | de_female+pt_male | 7% | 0.11 |
| 5 | x_hif_nlm_esf | mixn | hi_female+nl_male+es_female | 4% | 0.12 |
| 6 | x_chf_frm_nlm | mixn | cheerful_female+fr_male+nl_male | 6% | 0.18 |
| 7 | h_esf_cam | hybrid | es_female+casual_male | 20% | 0.20 |
| 8 | h_hif_ptf | hybrid | hi_female+pt_female | 6% | 0.21 |
| 9 | h_nlm_dem | hybrid | nl_male+de_male | 9% | 0.22 |
| 10 | x_him_ptf_esf | mixn | hi_male+pt_female+es_female | 7% | 0.24 |
| 11 | h_frf_nlf | hybrid | fr_female+nl_female | 7% | 0.25 |
| 12 | x_arm_esf_hif_dem | mixn | ar_male+es_female+hi_female+de_male | 5% | 0.26 |
| 13 | h_itf_itm | hybrid | it_female+it_male | 6% | 0.31 |
| 14 | h_him_itf | hybrid | hi_male+it_female | 10% | 0.32 |
| 15 | h_esf_caf | hybrid | es_female+casual_female | 27% | 0.32 |
| 16 | h_nlf_frm | hybrid | nl_female+fr_male | 4% | 0.33 |
| 17 | h_esf_nef | hybrid | es_female+neutral_female | 23% | 0.41 |
| 18 | x_def_ptm_caf | mixn | de_female+pt_male+casual_female | 10% | 0.43 |
| 19 | h_itf_nem | hybrid | it_female+neutral_male | 8% | 0.44 |
| 20 | x_esf_caf_dem_nlm | mixn | es_female+casual_female+de_male+nl_male | 5% | 0.51 |
| 21 | h_frm_nlm | hybrid | fr_male+nl_male | 5% | 0.60 |
| 22 | h_nlm_arm | hybrid | nl_male+ar_male | 6% | 0.66 |
| 23 | x_nlf_him_chf_def_frf | mixn | nl_female+hi_male+cheerful_female+de_female+fr_female | 6% | 0.68 |
| 24 | x_cam_esf_esm_caf_itf | mixn | casual_male+es_female+es_male+casual_female+it_female | 22% | 0.68 |
| 25 | x_itf_frm_nem | mixn | it_female+fr_male+neutral_male | 5% | 0.70 |
| 26 | x_dem_hif_itm | mixn | de_male+hi_female+it_male | 20% | 0.71 (duplicate) |
| 27 | x_caf_arm_esf_dem | mixn | casual_female+ar_male+es_female+de_male | 8% | 0.71 (duplicate) |
| 28 | x_him_esm_frf_dem_itm | mixn | hi_male+es_male+fr_female+de_male+it_male | 8% | 0.71 (duplicate) |
| 29 | h_him_def | hybrid | hi_male+de_female | 8% | 0.72 (duplicate) |
| 30 | h_hif_nem | hybrid | hi_female+neutral_male | 8% | 0.72 (duplicate) |
| 31 | x_ptf_itm_caf_itf | mixn | pt_female+it_male+casual_female+it_female | 8% | 0.73 (duplicate) |
| 32 | h_arm_chf | hybrid | ar_male+cheerful_female | 8% | 0.73 (duplicate) |
| 33 | h_frm_caf | hybrid | fr_male+casual_female | 1% | 0.74 (duplicate) |
| 34 | x_nef_cam_ptf | mixn | neutral_female+casual_male+pt_female | 16% | 0.75 (duplicate) |
| 35 | x_nlm_arm_nef_cam | mixn | nl_male+ar_male+neutral_female+casual_male | 8% | 0.76 (duplicate) |
| 36 | h_frm_esm | hybrid | fr_male+es_male | 3% | 0.78 (duplicate) |
| 37 | x_itf_frf_esf_caf_nlm | mixn | it_female+fr_female+es_female+casual_female+nl_male | 5% | 0.79 (duplicate) |
| 38 | h_him_esf | hybrid | hi_male+es_female | 7% | 0.80 (duplicate) |
| 39 | x_nem_him_cam | mixn | neutral_male+hi_male+casual_male | 9% | 0.82 (duplicate) |
| 40 | x_arm_nlm_itm_chf | mixn | ar_male+nl_male+it_male+cheerful_female | 5% | 0.82 (duplicate) |
| 41 | x_hif_ptm_chf_nem_nlm | mixn | hi_female+pt_male+cheerful_female+neutral_male+nl_male | 3% | 0.82 (duplicate) |
| 42 | x_esm_esf_itm | mixn | es_male+es_female+it_male | 21% | 0.83 (duplicate) |
| 43 | h_nlm_nlf | hybrid | nl_male+nl_female | 11% | 0.83 (duplicate) |
| 44 | x_him_itf_frf_def | mixn | hi_male+it_female+fr_female+de_female | 6% | 0.83 (duplicate) |
| 45 | x_itf_itm_caf | mixn | it_female+it_male+casual_female | 5% | 0.83 (duplicate) |
| 46 | x_ptf_hif_esf | mixn | pt_female+hi_female+es_female | 12% | 0.83 (duplicate) |
| 47 | h_him_esm | hybrid | hi_male+es_male | 5% | 0.84 (duplicate) |
| 48 | h_nlm_him | hybrid | nl_male+hi_male | 6% | 0.84 (duplicate) |
| 49 | h_frm_arm | hybrid | fr_male+ar_male | 1% | 0.84 (duplicate) |
| 50 | h_caf_chf | hybrid | casual_female+cheerful_female | 5% | 0.85 (duplicate) |
| 51 | h_frf_hif | hybrid | fr_female+hi_female | 3% | 0.86 (duplicate) |
| 52 | h_arm_nef | hybrid | ar_male+neutral_female | 20% | 0.86 (duplicate) |
| 53 | x_frf_nef_chf_ptm_def | mixn | fr_female+neutral_female+cheerful_female+pt_male+de_female | 0% | 0.86 (duplicate) |
| 54 | casual_female | base |  | 8% | 0.86 (duplicate) |
| 55 | x_arm_cam_itf | mixn | ar_male+casual_male+it_female | 3% | 0.86 (duplicate) |
| 56 | x_caf_chf_def_esm | mixn | casual_female+cheerful_female+de_female+es_male | 8% | 0.87 (duplicate) |
| 57 | x_itf_him_nlm_def_chf | mixn | it_female+hi_male+nl_male+de_female+cheerful_female | 8% | 0.87 (duplicate) |
| 58 | x_cam_nlm_itf | mixn | casual_male+nl_male+it_female | 13% | 0.87 (duplicate) |
| 59 | x_hif_nlf_frf_chf | mixn | hi_female+nl_female+fr_female+cheerful_female | 3% | 0.87 (duplicate) |
| 60 | h_nlf_nem | hybrid | nl_female+neutral_male | 16% | 0.88 (duplicate) |
| 61 | x_frm_him_itm_dem | mixn | fr_male+hi_male+it_male+de_male | 7% | 0.88 (duplicate) |
| 62 | x_arm_chf_itf_nlf_frm | mixn | ar_male+cheerful_female+it_female+nl_female+fr_male | 4% | 0.88 (duplicate) |
| 63 | pt_female | base |  | 8% | 0.89 (duplicate) |
| 64 | h_frf_nef | hybrid | fr_female+neutral_female | 10% | 0.89 (duplicate) |
| 65 | x_frf_him_nem_dem | mixn | fr_female+hi_male+neutral_male+de_male | 1% | 0.89 (duplicate) |
| 66 | x_frm_dem_esf | mixn | fr_male+de_male+es_female | 1% | 0.89 (duplicate) |
| 67 | h_ptf_itm | hybrid | pt_female+it_male | 5% | 0.89 (duplicate) |
| 68 | h_ptf_itf | hybrid | pt_female+it_female | 8% | 0.89 (duplicate) |
| 69 | h_frf_cam | hybrid | fr_female+casual_male | 21% | 0.90 (duplicate) |
| 70 | x_ptf_frf_nef | mixn | pt_female+fr_female+neutral_female | 8% | 0.90 (duplicate) |
| 71 | h_ptm_esf | hybrid | pt_male+es_female | 3% | 0.90 (duplicate) |
| 72 | h_him_dem | hybrid | hi_male+de_male | 11% | 0.90 (duplicate) |
| 73 | x_ptm_esf_nlm | mixn | pt_male+es_female+nl_male | 11% | 0.91 (duplicate) |
| 74 | x_hif_ptf_esm | mixn | hi_female+pt_female+es_male | 3% | 0.91 (duplicate) |
| 75 | x_frf_cam_esm_ptf | mixn | fr_female+casual_male+es_male+pt_female | 0% | 0.91 (duplicate) |
| 76 | h_itf_def | hybrid | it_female+de_female | 3% | 0.91 (duplicate) |
| 77 | h_arm_itm | hybrid | ar_male+it_male | 13% | 0.91 (duplicate) |
| 78 | x_nlf_frf_ptm | mixn | nl_female+fr_female+pt_male | 6% | 0.91 (duplicate) |
| 79 | x_esm_hif_cam | mixn | es_male+hi_female+casual_male | 15% | 0.91 (duplicate) |
| 80 | x_arm_caf_ptf_esf_frf | mixn | ar_male+casual_female+pt_female+es_female+fr_female | 7% | 0.91 (duplicate) |
| 81 | h_hif_caf | hybrid | hi_female+casual_female | 9% | 0.91 (duplicate) |
| 82 | h_chf_arm | hybrid | cheerful_female+ar_male | 5% | 0.91 (duplicate) |
| 83 | x_esf_ptf_esm | mixn | es_female+pt_female+es_male | 8% | 0.92 (duplicate) |
| 84 | h_esf_nlm | hybrid | es_female+nl_male | 7% | 0.92 (duplicate) |
| 85 | x_chf_ptm_nlm_nem_nlf | mixn | cheerful_female+pt_male+nl_male+neutral_male+nl_female | 8% | 0.92 (duplicate) |
| 86 | h_arm_cam | hybrid | ar_male+casual_male | 17% | 0.92 (duplicate) |
| 87 | x_esm_arm_frf | mixn | es_male+ar_male+fr_female | 28% | 0.92 (duplicate) |
| 88 | h_chf_cam | hybrid | cheerful_female+casual_male | 14% | 0.92 (duplicate) |
| 89 | h_ptm_esm | hybrid | pt_male+es_male | 7% | 0.92 (duplicate) |
| 90 | h_ptm_nlf | hybrid | pt_male+nl_female | 7% | 0.92 (duplicate) |
| 91 | h_frm_def | hybrid | fr_male+de_female | 1% | 0.92 (duplicate) |
| 92 | h_frm_nem | hybrid | fr_male+neutral_male | 6% | 0.92 (duplicate) |
| 93 | h_nlf_nef | hybrid | nl_female+neutral_female | 16% | 0.92 (duplicate) |
| 94 | h_frf_chf | hybrid | fr_female+cheerful_female | 5% | 0.92 (duplicate) |
| 95 | hi_female | base |  | 5% | 0.92 (duplicate) |
| 96 | h_arm_itf | hybrid | ar_male+it_female | 12% | 0.92 (duplicate) |
| 97 | x_hif_chf_nem | mixn | hi_female+cheerful_female+neutral_male | 5% | 0.92 (duplicate) |
| 98 | x_arm_nem_hif | mixn | ar_male+neutral_male+hi_female | 4% | 0.92 (duplicate) |
| 99 | neutral_female | base |  | 6% | 0.93 (duplicate) |
| 100 | x_chf_nem_esf_caf | mixn | cheerful_female+neutral_male+es_female+casual_female | 9% | 0.93 (duplicate) |
| 101 | h_caf_esm | hybrid | casual_female+es_male | 20% | 0.93 (duplicate) |
| 102 | h_arm_ptm | hybrid | ar_male+pt_male | 7% | 0.93 (duplicate) |
| 103 | h_arm_def | hybrid | ar_male+de_female | 10% | 0.93 (duplicate) |
| 104 | x_frm_itf_itm_cam | mixn | fr_male+it_female+it_male+casual_male | 1% | 0.93 (duplicate) |
| 105 | h_nlf_esf | hybrid | nl_female+es_female | 10% | 0.93 (duplicate) |
| 106 | x_arm_chf_esf_ptf | mixn | ar_male+cheerful_female+es_female+pt_female | 3% | 0.93 (duplicate) |
| 107 | h_def_dem | hybrid | de_female+de_male | 16% | 0.93 (duplicate) |
| 108 | x_nem_cam_ptf | mixn | neutral_male+casual_male+pt_female | 11% | 0.93 (duplicate) |
| 109 | x_frf_nlf_nem | mixn | fr_female+nl_female+neutral_male | 0% | 0.93 (duplicate) |
| 110 | h_arm_dem | hybrid | ar_male+de_male | 10% | 0.93 (duplicate) |
| 111 | h_him_nef | hybrid | hi_male+neutral_female | 11% | 0.93 (duplicate) |
| 112 | h_arm_frf | hybrid | ar_male+fr_female | 11% | 0.93 (duplicate) |
| 113 | casual_male | base |  | 9% | 0.93 (duplicate) |
| 114 | h_hif_arm | hybrid | hi_female+ar_male | 4% | 0.93 (duplicate) |
| 115 | x_arm_nlf_chf_esf_nlm | mixn | ar_male+nl_female+cheerful_female+es_female+nl_male | 6% | 0.94 (duplicate) |
| 116 | h_chf_itf | hybrid | cheerful_female+it_female | 11% | 0.94 (duplicate) |
| 117 | h_arm_nem | hybrid | ar_male+neutral_male | 14% | 0.94 (duplicate) |
| 118 | h_frm_itm | hybrid | fr_male+it_male | 6% | 0.94 (duplicate) |
| 119 | h_def_ptf | hybrid | de_female+pt_female | 11% | 0.94 (duplicate) |
| 120 | x_hif_caf_nlm_frf | mixn | hi_female+casual_female+nl_male+fr_female | 5% | 0.94 (duplicate) |
| 121 | h_itm_caf | hybrid | it_male+casual_female | 20% | 0.94 (duplicate) |
| 122 | h_itf_cam | hybrid | it_female+casual_male | 8% | 0.94 (duplicate) |
| 123 | x_ptm_chf_itf_esf | mixn | pt_male+cheerful_female+it_female+es_female | 11% | 0.94 (duplicate) |
| 124 | it_female | base |  | 4% | 0.94 (duplicate) |
| 125 | x_frm_chf_nlm | mixn | fr_male+cheerful_female+nl_male | 4% | 0.94 (duplicate) |
| 126 | x_frf_caf_nlm | mixn | fr_female+casual_female+nl_male | 0% | 0.94 (duplicate) |
| 127 | h_dem_nlf | hybrid | de_male+nl_female | 7% | 0.94 (duplicate) |
| 128 | h_hif_him | hybrid | hi_female+hi_male | 19% | 0.94 (duplicate) |
| 129 | h_esm_arm | hybrid | es_male+ar_male | 7% | 0.94 (duplicate) |
| 130 | h_ptm_caf | hybrid | pt_male+casual_female | 19% | 0.94 (duplicate) |
| 131 | h_arm_esm | hybrid | ar_male+es_male | 12% | 0.94 (duplicate) |
| 132 | h_caf_dem | hybrid | casual_female+de_male | 10% | 0.95 (duplicate) |
| 133 | h_frm_itf | hybrid | fr_male+it_female | 2% | 0.95 (duplicate) |
| 134 | h_dem_caf | hybrid | de_male+casual_female | 14% | 0.95 (duplicate) |
| 135 | h_ptm_def | hybrid | pt_male+de_female | 17% | 0.95 (duplicate) |
| 136 | h_him_cam | hybrid | hi_male+casual_male | 13% | 0.95 (duplicate) |
| 137 | h_him_chf | hybrid | hi_male+cheerful_female | 10% | 0.95 (duplicate) |
| 138 | h_itf_nef | hybrid | it_female+neutral_female | 19% | 0.95 (duplicate) |
| 139 | h_esf_nem | hybrid | es_female+neutral_male | 16% | 0.95 (duplicate) |
| 140 | h_frm_esf | hybrid | fr_male+es_female | 12% | 0.95 (duplicate) |
| 141 | h_arm_caf | hybrid | ar_male+casual_female | 9% | 0.95 (duplicate) |
| 142 | h_chf_nef | hybrid | cheerful_female+neutral_female | 19% | 0.95 (duplicate) |
| 143 | h_nlm_cam | hybrid | nl_male+casual_male | 17% | 0.95 (duplicate) |
| 144 | h_him_ptm | hybrid | hi_male+pt_male | 15% | 0.95 (duplicate) |
| 145 | h_arm_nlf | hybrid | ar_male+nl_female | 9% | 0.95 (duplicate) |
| 146 | ar_male | base |  | 3% | 0.95 (duplicate) |
| 147 | h_hif_cam | hybrid | hi_female+casual_male | 17% | 0.95 (duplicate) |
| 148 | h_esf_arm | hybrid | es_female+ar_male | 7% | 0.96 (duplicate) |
| 149 | h_caf_cam | hybrid | casual_female+casual_male | 10% | 0.96 (duplicate) |
| 150 | h_frm_cam | hybrid | fr_male+casual_male | 6% | 0.96 (duplicate) |
| 151 | h_caf_him | hybrid | casual_female+hi_male | 5% | 0.96 (duplicate) |
| 152 | h_def_nef | hybrid | de_female+neutral_female | 22% | 0.96 (duplicate) |
| 153 | h_frm_dem | hybrid | fr_male+de_male | 5% | 0.96 (duplicate) |
| 154 | h_ptf_nem | hybrid | pt_female+neutral_male | 5% | 0.96 (duplicate) |
| 155 | h_nlm_itm | hybrid | nl_male+it_male | 10% | 0.96 (duplicate) |
| 156 | h_arm_hif | hybrid | ar_male+hi_female | 14% | 0.96 (duplicate) |
| 157 | h_def_arm | hybrid | de_female+ar_male | 6% | 0.96 (duplicate) |
| 158 | h_def_esm | hybrid | de_female+es_male | 10% | 0.96 (duplicate) |
| 159 | h_ptf_cam | hybrid | pt_female+casual_male | 11% | 0.96 (duplicate) |
| 160 | h_caf_arm | hybrid | casual_female+ar_male | 4% | 0.96 (duplicate) |
| 161 | h_nef_ptf | hybrid | neutral_female+pt_female | 12% | 0.96 (duplicate) |
| 162 | h_chf_caf | hybrid | cheerful_female+casual_female | 6% | 0.96 (duplicate) |
| 163 | h_dem_nlm | hybrid | de_male+nl_male | 3% | 0.96 (duplicate) |
| 164 | de_male | base |  | 7% | 0.96 (duplicate) |
| 165 | h_esm_def | hybrid | es_male+de_female | 8% | 0.96 (duplicate) |
| 166 | x_nef_cam_itf | mixn | neutral_female+casual_male+it_female | 10% | 0.96 (duplicate) |
| 167 | h_ptm_hif | hybrid | pt_male+hi_female | 5% | 0.96 (duplicate) |
| 168 | h_frf_nem | hybrid | fr_female+neutral_male | 5% | 0.96 (duplicate) |
| 169 | h_frf_itm | hybrid | fr_female+it_male | 4% | 0.96 (duplicate) |
| 170 | h_frf_him | hybrid | fr_female+hi_male | 4% | 0.96 (duplicate) |
| 171 | h_ptm_dem | hybrid | pt_male+de_male | 13% | 0.96 (duplicate) |
| 172 | neutral_male | base |  | 5% | 0.96 (duplicate) |
| 173 | h_frf_ptf | hybrid | fr_female+pt_female | 6% | 0.97 (duplicate) |
| 174 | h_arm_nlm | hybrid | ar_male+nl_male | 7% | 0.97 (duplicate) |
| 175 | h_esm_cam | hybrid | es_male+casual_male | 14% | 0.97 (duplicate) |
| 176 | h_him_itm | hybrid | hi_male+it_male | 10% | 0.97 (duplicate) |
| 177 | h_him_caf | hybrid | hi_male+casual_female | 21% | 0.97 (duplicate) |
| 178 | h_chf_nlf | hybrid | cheerful_female+nl_female | 10% | 0.97 (duplicate) |
| 179 | h_nlm_def | hybrid | nl_male+de_female | 12% | 0.97 (duplicate) |
| 180 | h_him_frm | hybrid | hi_male+fr_male | 7% | 0.97 (duplicate) |
| 181 | h_him_arm | hybrid | hi_male+ar_male | 4% | 0.97 (duplicate) |
| 182 | h_esm_nef | hybrid | es_male+neutral_female | 24% | 0.97 (duplicate) |
| 183 | h_ptm_arm | hybrid | pt_male+ar_male | 5% | 0.97 (duplicate) |
| 184 | h_nlf_chf | hybrid | nl_female+cheerful_female | 5% | 0.97 (duplicate) |
| 185 | h_ptm_itm | hybrid | pt_male+it_male | 10% | 0.97 (duplicate) |
| 186 | h_dem_itf | hybrid | de_male+it_female | 7% | 0.97 (duplicate) |
| 187 | h_esf_ptf | hybrid | es_female+pt_female | 11% | 0.97 (duplicate) |
| 188 | h_esf_ptm | hybrid | es_female+pt_male | 11% | 0.97 (duplicate) |
| 189 | h_him_nlm | hybrid | hi_male+nl_male | 6% | 0.97 (duplicate) |
| 190 | h_esf_esm | hybrid | es_female+es_male | 20% | 0.97 (duplicate) |
| 191 | h_esf_dem | hybrid | es_female+de_male | 10% | 0.97 (duplicate) |
| 192 | h_nlm_nef | hybrid | nl_male+neutral_female | 19% | 0.97 (duplicate) |
| 193 | h_nlm_hif | hybrid | nl_male+hi_female | 6% | 0.97 (duplicate) |
| 194 | h_arm_esf | hybrid | ar_male+es_female | 7% | 0.97 (duplicate) |
| 195 | h_him_nlf | hybrid | hi_male+nl_female | 5% | 0.97 (duplicate) |
| 196 | h_def_itm | hybrid | de_female+it_male | 13% | 0.97 (duplicate) |
| 197 | h_itf_caf | hybrid | it_female+casual_female | 16% | 0.97 (duplicate) |
| 198 | h_ptf_caf | hybrid | pt_female+casual_female | 22% | 0.97 (duplicate) |
| 199 | h_nem_nef | hybrid | neutral_male+neutral_female | 14% | 0.97 (duplicate) |
| 200 | h_nlf_caf | hybrid | nl_female+casual_female | 18% | 0.97 (duplicate) |
| 201 | h_cam_nef | hybrid | casual_male+neutral_female | 18% | 0.97 (duplicate) |
| 202 | h_esm_chf | hybrid | es_male+cheerful_female | 11% | 0.97 (duplicate) |
| 203 | h_esm_dem | hybrid | es_male+de_male | 10% | 0.97 (duplicate) |
| 204 | h_itm_nem | hybrid | it_male+neutral_male | 16% | 0.97 (duplicate) |
| 205 | h_hif_frf | hybrid | hi_female+fr_female | 7% | 0.97 (duplicate) |
| 206 | h_cam_nlf | hybrid | casual_male+nl_female | 9% | 0.97 (duplicate) |
| 207 | h_nef_arm | hybrid | neutral_female+ar_male | 5% | 0.97 (duplicate) |
| 208 | h_dem_nef | hybrid | de_male+neutral_female | 15% | 0.97 (duplicate) |
| 209 | h_frf_arm | hybrid | fr_female+ar_male | 3% | 0.97 (duplicate) |
| 210 | h_nem_arm | hybrid | neutral_male+ar_male | 3% | 0.97 (duplicate) |
| 211 | h_nlm_esm | hybrid | nl_male+es_male | 5% | 0.97 (duplicate) |
| 212 | h_hif_itf | hybrid | hi_female+it_female | 8% | 0.97 (duplicate) |
| 213 | x_hif_nlf_nem | mixn | hi_female+nl_female+neutral_male | 5% | 0.97 (duplicate) |
| 214 | h_nef_caf | hybrid | neutral_female+casual_female | 9% | 0.97 (duplicate) |
| 215 | h_esm_nem | hybrid | es_male+neutral_male | 13% | 0.97 (duplicate) |
| 216 | h_arm_frm | hybrid | ar_male+fr_male | 7% | 0.97 (duplicate) |
| 217 | h_def_caf | hybrid | de_female+casual_female | 28% | 0.97 (duplicate) |
| 218 | h_itm_esm | hybrid | it_male+es_male | 8% | 0.97 (duplicate) |
| 219 | h_dem_arm | hybrid | de_male+ar_male | 5% | 0.97 (duplicate) |
| 220 | h_itm_cam | hybrid | it_male+casual_male | 15% | 0.97 (duplicate) |
| 221 | h_ptm_itf | hybrid | pt_male+it_female | 14% | 0.97 (duplicate) |
| 222 | h_itm_arm | hybrid | it_male+ar_male | 5% | 0.97 (duplicate) |
| 223 | h_itm_nef | hybrid | it_male+neutral_female | 26% | 0.97 (duplicate) |
| 224 | h_ptm_nem | hybrid | pt_male+neutral_male | 18% | 0.97 (duplicate) |
| 225 | h_arm_ptf | hybrid | ar_male+pt_female | 5% | 0.97 (duplicate) |
| 226 | h_dem_esf | hybrid | de_male+es_female | 6% | 0.97 (duplicate) |
| 227 | h_itm_nlf | hybrid | it_male+nl_female | 12% | 0.97 (duplicate) |
| 228 | h_def_cam | hybrid | de_female+casual_male | 10% | 0.97 (duplicate) |
| 229 | h_itf_arm | hybrid | it_female+ar_male | 0% | 0.97 (duplicate) |
| 230 | h_nem_caf | hybrid | neutral_male+casual_female | 12% | 0.97 (duplicate) |
| 231 | h_chf_him | hybrid | cheerful_female+hi_male | 7% | 0.97 (duplicate) |
| 232 | h_hif_nlm | hybrid | hi_female+nl_male | 5% | 0.97 (duplicate) |
| 233 | h_ptm_cam | hybrid | pt_male+casual_male | 33% | 0.97 (duplicate) |
| 234 | h_nem_cam | hybrid | neutral_male+casual_male | 8% | 0.98 (duplicate) |
| 235 | h_chf_esf | hybrid | cheerful_female+es_female | 16% | 0.98 (duplicate) |
| 236 | h_dem_nem | hybrid | de_male+neutral_male | 19% | 0.98 (duplicate) |
| 237 | h_def_nem | hybrid | de_female+neutral_male | 18% | 0.98 (duplicate) |
| 238 | h_caf_nem | hybrid | casual_female+neutral_male | 9% | 0.98 (duplicate) |
| 239 | h_nlm_itf | hybrid | nl_male+it_female | 9% | 0.98 (duplicate) |
| 240 | h_cam_caf | hybrid | casual_male+casual_female | 12% | 0.98 (duplicate) |
| 241 | h_caf_nef | hybrid | casual_female+neutral_female | 12% | 0.98 (duplicate) |
| 242 | h_arm_him | hybrid | ar_male+hi_male | 13% | 0.98 (duplicate) |
| 243 | h_frf_ptm | hybrid | fr_female+pt_male | 2% | 0.98 (duplicate) |
| 244 | h_cam_dem | hybrid | casual_male+de_male | 14% | 0.98 (duplicate) |
| 245 | h_itf_nlf | hybrid | it_female+nl_female | 4% | 0.98 (duplicate) |
| 246 | h_chf_nem | hybrid | cheerful_female+neutral_male | 10% | 0.98 (duplicate) |
| 247 | h_caf_frm | hybrid | casual_female+fr_male | 5% | 0.98 (duplicate) |
| 248 | h_ptm_chf | hybrid | pt_male+cheerful_female | 4% | 0.98 (duplicate) |
| 249 | h_him_ptf | hybrid | hi_male+pt_female | 9% | 0.98 (duplicate) |
| 250 | h_frf_esf | hybrid | fr_female+es_female | 11% | 0.98 (duplicate) |
| 251 | h_esm_itf | hybrid | es_male+it_female | 11% | 0.98 (duplicate) |
| 252 | h_hif_dem | hybrid | hi_female+de_male | 10% | 0.98 (duplicate) |
| 253 | nl_female | base |  | 8% | 0.98 (duplicate) |
| 254 | h_caf_itm | hybrid | casual_female+it_male | 7% | 0.98 (duplicate) |
| 255 | h_cam_him | hybrid | casual_male+hi_male | 10% | 0.98 (duplicate) |
| 256 | fr_male | base |  | 0% | 0.98 (duplicate) |
| 257 | h_ptf_dem | hybrid | pt_female+de_male | 6% | 0.98 (duplicate) |
| 258 | h_nef_itf | hybrid | neutral_female+it_female | 5% | 0.98 (duplicate) |
| 259 | h_chf_def | hybrid | cheerful_female+de_female | 10% | 0.98 (duplicate) |
| 260 | h_ptm_nef | hybrid | pt_male+neutral_female | 29% | 0.98 (duplicate) |
| 261 | h_cam_itf | hybrid | casual_male+it_female | 9% | 0.98 (duplicate) |
| 262 | h_dem_cam | hybrid | de_male+casual_male | 7% | 0.98 (duplicate) |
| 263 | h_ptm_him | hybrid | pt_male+hi_male | 9% | 0.98 (duplicate) |
| 264 | h_chf_itm | hybrid | cheerful_female+it_male | 14% | 0.98 (duplicate) |
| 265 | h_cam_frf | hybrid | casual_male+fr_female | 5% | 0.98 (duplicate) |
| 266 | h_itm_nlm | hybrid | it_male+nl_male | 5% | 0.98 (duplicate) |
| 267 | h_chf_dem | hybrid | cheerful_female+de_male | 14% | 0.98 (duplicate) |
| 268 | h_ptm_nlm | hybrid | pt_male+nl_male | 3% | 0.98 (duplicate) |
| 269 | h_esf_itf | hybrid | es_female+it_female | 8% | 0.98 (duplicate) |
| 270 | h_esm_nlf | hybrid | es_male+nl_female | 9% | 0.98 (duplicate) |
| 271 | h_hif_chf | hybrid | hi_female+cheerful_female | 8% | 0.98 (duplicate) |
| 272 | h_him_nem | hybrid | hi_male+neutral_male | 9% | 0.98 (duplicate) |
| 273 | h_nlf_arm | hybrid | nl_female+ar_male | 5% | 0.98 (duplicate) |
| 274 | h_caf_nlm | hybrid | casual_female+nl_male | 6% | 0.98 (duplicate) |
| 275 | h_frf_itf | hybrid | fr_female+it_female | 9% | 0.98 (duplicate) |
| 276 | h_nlm_nem | hybrid | nl_male+neutral_male | 14% | 0.98 (duplicate) |
| 277 | es_male | base |  | 6% | 0.98 (duplicate) |
| 278 | h_nlm_ptf | hybrid | nl_male+pt_female | 14% | 0.98 (duplicate) |
| 279 | it_male | base |  | 7% | 0.98 (duplicate) |
| 280 | h_frm_nef | hybrid | fr_male+neutral_female | 8% | 0.98 (duplicate) |
| 281 | h_itf_dem | hybrid | it_female+de_male | 11% | 0.98 (duplicate) |
| 282 | h_cam_hif | hybrid | casual_male+hi_female | 8% | 0.98 (duplicate) |
| 283 | h_ptm_frf | hybrid | pt_male+fr_female | 5% | 0.98 (duplicate) |
| 284 | h_ptf_nlf | hybrid | pt_female+nl_female | 3% | 0.98 (duplicate) |
| 285 | h_frf_nlm | hybrid | fr_female+nl_male | 3% | 0.98 (duplicate) |
| 286 | h_hif_esm | hybrid | hi_female+es_male | 7% | 0.98 (duplicate) |
| 287 | h_nem_hif | hybrid | neutral_male+hi_female | 5% | 0.98 (duplicate) |
| 288 | h_hif_nef | hybrid | hi_female+neutral_female | 14% | 0.98 (duplicate) |
| 289 | h_nef_nlf | hybrid | neutral_female+nl_female | 8% | 0.98 (duplicate) |
| 290 | h_ptf_arm | hybrid | pt_female+ar_male | 4% | 0.98 (duplicate) |
| 291 | h_nef_dem | hybrid | neutral_female+de_male | 8% | 0.98 (duplicate) |
| 292 | h_itm_ptm | hybrid | it_male+pt_male | 6% | 0.98 (duplicate) |
| 293 | h_nlf_itf | hybrid | nl_female+it_female | 7% | 0.98 (duplicate) |
| 294 | h_cam_arm | hybrid | casual_male+ar_male | 5% | 0.98 (duplicate) |
| 295 | h_cam_esm | hybrid | casual_male+es_male | 10% | 0.98 (duplicate) |
| 296 | h_esm_him | hybrid | es_male+hi_male | 13% | 0.98 (duplicate) |
| 297 | h_itm_frm | hybrid | it_male+fr_male | 8% | 0.98 (duplicate) |
| 298 | h_ptf_frm | hybrid | pt_female+fr_male | 4% | 0.98 (duplicate) |
| 299 | h_itm_chf | hybrid | it_male+cheerful_female | 5% | 0.98 (duplicate) |
| 300 | h_cam_itm | hybrid | casual_male+it_male | 9% | 0.98 (duplicate) |
| 301 | h_esf_nlf | hybrid | es_female+nl_female | 12% | 0.98 (duplicate) |
| 302 | h_frm_nlf | hybrid | fr_male+nl_female | 0% | 0.98 (duplicate) |
| 303 | de_female | base |  | 5% | 0.98 (duplicate) |
| 304 | h_cam_nem | hybrid | casual_male+neutral_male | 17% | 0.98 (duplicate) |
| 305 | h_frm_him | hybrid | fr_male+hi_male | 5% | 0.98 (duplicate) |
| 306 | cheerful_female | base |  | 5% | 0.98 (duplicate) |
| 307 | h_itf_ptf | hybrid | it_female+pt_female | 8% | 0.98 (duplicate) |
| 308 | h_nef_hif | hybrid | neutral_female+hi_female | 9% | 0.98 (duplicate) |
| 309 | nl_male | base |  | 5% | 0.98 (duplicate) |
| 310 | h_esf_chf | hybrid | es_female+cheerful_female | 5% | 0.98 (duplicate) |
| 311 | h_itm_dem | hybrid | it_male+de_male | 11% | 0.98 (duplicate) |
| 312 | h_frf_dem | hybrid | fr_female+de_male | 4% | 0.98 (duplicate) |
| 313 | h_ptf_ptm | hybrid | pt_female+pt_male | 5% | 0.98 (duplicate) |
| 314 | h_nlf_dem | hybrid | nl_female+de_male | 9% | 0.98 (duplicate) |
| 315 | h_nem_esm | hybrid | neutral_male+es_male | 9% | 0.98 (duplicate) |
| 316 | hi_male | base |  | 6% | 0.98 (duplicate) |
| 317 | h_nem_frm | hybrid | neutral_male+fr_male | 6% | 0.98 (duplicate) |
| 318 | h_nem_def | hybrid | neutral_male+de_female | 4% | 0.98 (duplicate) |
| 319 | h_esf_itm | hybrid | es_female+it_male | 11% | 0.98 (duplicate) |
| 320 | h_caf_itf | hybrid | casual_female+it_female | 10% | 0.98 (duplicate) |
| 321 | h_hif_def | hybrid | hi_female+de_female | 8% | 0.98 (duplicate) |
| 322 | h_itf_nlm | hybrid | it_female+nl_male | 4% | 0.98 (duplicate) |
| 323 | h_nef_chf | hybrid | neutral_female+cheerful_female | 5% | 0.98 (duplicate) |
| 324 | h_chf_nlm | hybrid | cheerful_female+nl_male | 7% | 0.98 (duplicate) |
| 325 | es_female | base |  | 6% | 0.98 (duplicate) |
| 326 | h_nlm_frm | hybrid | nl_male+fr_male | 4% | 0.98 (duplicate) |
| 327 | h_frf_caf | hybrid | fr_female+casual_female | 5% | 0.98 (duplicate) |
| 328 | h_nef_cam | hybrid | neutral_female+casual_male | 7% | 0.98 (duplicate) |
| 329 | h_him_frf | hybrid | hi_male+fr_female | 9% | 0.98 (duplicate) |
| 330 | h_def_hif | hybrid | de_female+hi_female | 7% | 0.98 (duplicate) |
| 331 | h_hif_itm | hybrid | hi_female+it_male | 7% | 0.98 (duplicate) |
| 332 | h_esm_ptf | hybrid | es_male+pt_female | 10% | 0.98 (duplicate) |
| 333 | h_nlm_ptm | hybrid | nl_male+pt_male | 8% | 0.98 (duplicate) |
| 334 | h_hif_nlf | hybrid | hi_female+nl_female | 5% | 0.98 (duplicate) |
| 335 | h_itf_esm | hybrid | it_female+es_male | 7% | 0.99 (duplicate) |
| 336 | h_cam_chf | hybrid | casual_male+cheerful_female | 5% | 0.99 (duplicate) |
| 337 | h_def_itf | hybrid | de_female+it_female | 9% | 0.99 (duplicate) |
| 338 | h_nem_itf | hybrid | neutral_male+it_female | 10% | 0.99 (duplicate) |
| 339 | h_esf_him | hybrid | es_female+hi_male | 8% | 0.99 (duplicate) |
| 340 | h_cam_ptf | hybrid | casual_male+pt_female | 12% | 0.99 (duplicate) |
| 341 | h_frm_chf | hybrid | fr_male+cheerful_female | 0% | 0.99 (duplicate) |
| 342 | h_chf_hif | hybrid | cheerful_female+hi_female | 7% | 0.99 (duplicate) |
| 343 | h_nlf_cam | hybrid | nl_female+casual_male | 11% | 0.99 (duplicate) |
| 344 | h_nef_ptm | hybrid | neutral_female+pt_male | 6% | 0.99 (duplicate) |
| 345 | h_nlf_ptm | hybrid | nl_female+pt_male | 4% | 0.99 (duplicate) |
| 346 | h_itm_esf | hybrid | it_male+es_female | 11% | 0.99 (duplicate) |
| 347 | h_def_him | hybrid | de_female+hi_male | 7% | 0.99 (duplicate) |
| 348 | h_cam_frm | hybrid | casual_male+fr_male | 6% | 0.99 (duplicate) |
| 349 | h_dem_chf | hybrid | de_male+cheerful_female | 7% | 0.99 (duplicate) |
| 350 | h_esm_frf | hybrid | es_male+fr_female | 7% | 0.99 (duplicate) |
| 351 | h_caf_esf | hybrid | casual_female+es_female | 10% | 0.99 (duplicate) |
| 352 | h_nlf_him | hybrid | nl_female+hi_male | 8% | 0.99 (duplicate) |
| 353 | h_nef_nem | hybrid | neutral_female+neutral_male | 12% | 0.99 (duplicate) |
| 354 | h_nef_him | hybrid | neutral_female+hi_male | 10% | 0.99 (duplicate) |
| 355 | h_chf_ptf | hybrid | cheerful_female+pt_female | 14% | 0.99 (duplicate) |
| 356 | h_caf_nlf | hybrid | casual_female+nl_female | 10% | 0.99 (duplicate) |
| 357 | h_hif_esf | hybrid | hi_female+es_female | 9% | 0.99 (duplicate) |
| 358 | h_esm_frm | hybrid | es_male+fr_male | 7% | 0.99 (duplicate) |
| 359 | h_nem_esf | hybrid | neutral_male+es_female | 7% | 0.99 (duplicate) |
| 360 | h_ptf_him | hybrid | pt_female+hi_male | 9% | 0.99 (duplicate) |
| 361 | h_dem_def | hybrid | de_male+de_female | 5% | 0.99 (duplicate) |
| 362 | h_ptm_ptf | hybrid | pt_male+pt_female | 12% | 0.99 (duplicate) |
| 363 | h_itm_def | hybrid | it_male+de_female | 9% | 0.99 (duplicate) |
| 364 | h_esm_nlm | hybrid | es_male+nl_male | 8% | 0.99 (duplicate) |
| 365 | h_caf_hif | hybrid | casual_female+hi_female | 5% | 0.99 (duplicate) |
| 366 | h_nef_nlm | hybrid | neutral_female+nl_male | 3% | 0.99 (duplicate) |
| 367 | h_def_frf | hybrid | de_female+fr_female | 6% | 0.99 (duplicate) |
| 368 | h_def_esf | hybrid | de_female+es_female | 11% | 0.99 (duplicate) |
| 369 | h_nem_him | hybrid | neutral_male+hi_male | 8% | 0.99 (duplicate) |
| 370 | h_ptf_chf | hybrid | pt_female+cheerful_female | 6% | 0.99 (duplicate) |
| 371 | h_nem_ptf | hybrid | neutral_male+pt_female | 10% | 0.99 (duplicate) |
| 372 | h_cam_def | hybrid | casual_male+de_female | 5% | 0.99 (duplicate) |
| 373 | h_itf_him | hybrid | it_female+hi_male | 4% | 0.99 (duplicate) |
| 374 | h_ptf_def | hybrid | pt_female+de_female | 5% | 0.99 (duplicate) |
| 375 | h_nem_ptm | hybrid | neutral_male+pt_male | 7% | 0.99 (duplicate) |
| 376 | h_nlf_itm | hybrid | nl_female+it_male | 10% | 0.99 (duplicate) |
| 377 | h_frm_ptf | hybrid | fr_male+pt_female | 5% | 0.99 (duplicate) |
| 378 | h_nem_dem | hybrid | neutral_male+de_male | 10% | 0.99 (duplicate) |
| 379 | h_chf_frf | hybrid | cheerful_female+fr_female | 7% | 0.99 (duplicate) |
| 380 | h_esf_def | hybrid | es_female+de_female | 11% | 0.99 (duplicate) |
| 381 | h_chf_esm | hybrid | cheerful_female+es_male | 14% | 0.99 (duplicate) |
| 382 | h_esm_itm | hybrid | es_male+it_male | 5% | 0.99 (duplicate) |
| 383 | h_itm_ptf | hybrid | it_male+pt_female | 16% | 0.99 (duplicate) |
| 384 | h_cam_nlm | hybrid | casual_male+nl_male | 8% | 0.99 (duplicate) |
| 385 | h_cam_esf | hybrid | casual_male+es_female | 8% | 0.99 (duplicate) |
| 386 | h_hif_frm | hybrid | hi_female+fr_male | 5% | 0.99 (duplicate) |
| 387 | h_nlf_nlm | hybrid | nl_female+nl_male | 4% | 0.99 (duplicate) |
| 388 | h_dem_him | hybrid | de_male+hi_male | 7% | 0.99 (duplicate) |
| 389 | h_nem_chf | hybrid | neutral_male+cheerful_female | 3% | 0.99 (duplicate) |
| 390 | h_nem_itm | hybrid | neutral_male+it_male | 6% | 0.99 (duplicate) |
| 391 | h_itm_him | hybrid | it_male+hi_male | 7% | 0.99 (duplicate) |
| 392 | h_dem_frm | hybrid | de_male+fr_male | 4% | 0.99 (duplicate) |
| 393 | h_caf_def | hybrid | casual_female+de_female | 6% | 0.99 (duplicate) |
| 394 | h_frm_hif | hybrid | fr_male+hi_female | 3% | 0.99 (duplicate) |
| 395 | h_frf_def | hybrid | fr_female+de_female | 5% | 0.99 (duplicate) |
| 396 | h_him_hif | hybrid | hi_male+hi_female | 5% | 0.99 (duplicate) |
| 397 | h_cam_ptm | hybrid | casual_male+pt_male | 9% | 0.99 (duplicate) |
| 398 | h_nef_esm | hybrid | neutral_female+es_male | 10% | 0.99 (duplicate) |
| 399 | h_nlm_caf | hybrid | nl_male+casual_female | 25% | 0.99 (duplicate) |
| 400 | h_nef_frf | hybrid | neutral_female+fr_female | 4% | 0.99 (duplicate) |
| 401 | h_esf_frm | hybrid | es_female+fr_male | 5% | 0.99 (duplicate) |
| 402 | h_esm_esf | hybrid | es_male+es_female | 10% | 0.99 (duplicate) |
| 403 | h_nlm_frf | hybrid | nl_male+fr_female | 5% | 0.99 (duplicate) |
| 404 | h_chf_frm | hybrid | cheerful_female+fr_male | 5% | 0.99 (duplicate) |
| 405 | h_frm_ptm | hybrid | fr_male+pt_male | 5% | 0.99 (duplicate) |
| 406 | h_itf_esf | hybrid | it_female+es_female | 6% | 0.99 (duplicate) |
| 407 | h_nlm_chf | hybrid | nl_male+cheerful_female | 6% | 0.99 (duplicate) |
| 408 | h_ptf_esm | hybrid | pt_female+es_male | 7% | 0.99 (duplicate) |
| 409 | h_ptf_hif | hybrid | pt_female+hi_female | 7% | 0.99 (duplicate) |
| 410 | h_ptf_nlm | hybrid | pt_female+nl_male | 5% | 0.99 (duplicate) |
| 411 | h_nlf_hif | hybrid | nl_female+hi_female | 7% | 0.99 (duplicate) |
| 412 | h_itf_chf | hybrid | it_female+cheerful_female | 3% | 0.99 (duplicate) |
| 413 | h_itm_hif | hybrid | it_male+hi_female | 9% | 0.99 (duplicate) |
| 414 | h_itf_frm | hybrid | it_female+fr_male | 0% | 0.99 (duplicate) |
| 415 | h_nef_def | hybrid | neutral_female+de_female | 5% | 0.99 (duplicate) |
| 416 | h_def_chf | hybrid | de_female+cheerful_female | 10% | 0.99 (duplicate) |
| 417 | h_dem_esm | hybrid | de_male+es_male | 11% | 0.99 (duplicate) |
| 418 | h_esm_ptm | hybrid | es_male+pt_male | 11% | 0.99 (duplicate) |
| 419 | h_dem_hif | hybrid | de_male+hi_female | 5% | 0.99 (duplicate) |
| 420 | h_nlf_def | hybrid | nl_female+de_female | 12% | 0.99 (duplicate) |
| 421 | h_itf_ptm | hybrid | it_female+pt_male | 5% | 0.99 (duplicate) |
| 422 | h_nef_itm | hybrid | neutral_female+it_male | 6% | 0.99 (duplicate) |
| 423 | h_frf_esm | hybrid | fr_female+es_male | 0% | 0.99 (duplicate) |
| 424 | h_itm_frf | hybrid | it_male+fr_female | 9% | 0.99 (duplicate) |
| 425 | h_nef_esf | hybrid | neutral_female+es_female | 8% | 0.99 (duplicate) |
| 426 | h_nlm_esf | hybrid | nl_male+es_female | 7% | 0.99 (duplicate) |
| 427 | h_nem_frf | hybrid | neutral_male+fr_female | 5% | 0.99 (duplicate) |
| 428 | h_esf_hif | hybrid | es_female+hi_female | 10% | 0.99 (duplicate) |
| 429 | h_nef_frm | hybrid | neutral_female+fr_male | 5% | 0.99 (duplicate) |
| 430 | h_hif_ptm | hybrid | hi_female+pt_male | 8% | 0.99 (duplicate) |
| 431 | h_nlf_ptf | hybrid | nl_female+pt_female | 10% | 0.99 (duplicate) |
| 432 | h_frm_frf | hybrid | fr_male+fr_female | 0% | 0.99 (duplicate) |
| 433 | h_nem_nlf | hybrid | neutral_male+nl_female | 7% | 0.99 (duplicate) |
| 434 | h_def_frm | hybrid | de_female+fr_male | 6% | 0.99 (duplicate) |
| 435 | h_nem_nlm | hybrid | neutral_male+nl_male | 5% | 0.99 (duplicate) |
| 436 | h_chf_ptm | hybrid | cheerful_female+pt_male | 11% | 0.99 (duplicate) |
| 437 | h_itf_hif | hybrid | it_female+hi_female | 4% | 0.99 (duplicate) |
| 438 | h_def_nlm | hybrid | de_female+nl_male | 4% | 0.99 (duplicate) |
| 439 | h_ptm_frm | hybrid | pt_male+fr_male | 5% | 0.99 (duplicate) |
| 440 | h_nlf_frf | hybrid | nl_female+fr_female | 4% | 0.99 (duplicate) |
| 441 | h_ptf_frf | hybrid | pt_female+fr_female | 8% | 0.99 (duplicate) |
| 442 | h_esm_hif | hybrid | es_male+hi_female | 9% | 0.99 (duplicate) |
| 443 | h_ptf_esf | hybrid | pt_female+es_female | 4% | 0.99 (duplicate) |
| 444 | h_itf_frf | hybrid | it_female+fr_female | 3% | 0.99 (duplicate) |
| 445 | h_caf_ptf | hybrid | casual_female+pt_female | 9% | 0.99 (duplicate) |
| 446 | h_caf_frf | hybrid | casual_female+fr_female | 4% | 0.99 (duplicate) |
| 447 | h_dem_ptf | hybrid | de_male+pt_female | 8% | 0.99 (duplicate) |
| 448 | h_dem_ptm | hybrid | de_male+pt_male | 5% | 0.99 (duplicate) |
| 449 | h_nlf_esm | hybrid | nl_female+es_male | 5% | 0.99 (duplicate) |
| 450 | h_frf_frm | hybrid | fr_female+fr_male | 0% | 0.99 (duplicate) |
| 451 | h_caf_ptm | hybrid | casual_female+pt_male | 11% | 0.99 (duplicate) |
| 452 | h_dem_frf | hybrid | de_male+fr_female | 8% | 0.99 (duplicate) |
| 453 | h_def_nlf | hybrid | de_female+nl_female | 5% | 0.99 (duplicate) |
| 454 | pt_male | base |  | 7% | 0.99 (duplicate) |
| 455 | h_esf_frf | hybrid | es_female+fr_female | 5% | 0.99 (duplicate) |

## The roster: one row per speaker

The 500 voices form **20 clusters** at cosine >= 0.7 (connected components, so a chain of near-duplicates counts once). A cluster is one speaker under several names, so only one row here buys any acoustic diversity, but which NAME to generate with depends on what is wanted:

- **safe** is the member that degenerates least, then reads best. Use it when a bad take is expensive.
- **accurate** is the member with the lowest median WER. It is often a hybrid, which reads the same speaker's timbre with another voice's articulation, and it usually pays for that with a higher runaway rate.
- `words/s` is the safe pick's delivery, kept because it separates voices the embedding cannot: same speaker, different pace.

Every figure is the **first attempt**, the unaided voice, matching the tables above. With the retry loop on, about three quarters of the runaway takes come good on a second or third seed, so the runaway column is the rate at which a generator would have to redo work, not the rate at which it would ship a broken file.

| # | safe | median | mean | runaway | words/s | accurate | median | runaway |
|---|---|---|---|---|---|---|---|---|
| 1 | `x_frf_nlf_nem` | 0.0% | 3.5% | 0.0% | 2.81 | `fr_female` | 0.0% | 0.0% |
| 2 | `es_male` | 5.9% | 10.6% | 0.0% | 2.15 | `h_frf_esm` | 0.0% | 6.7% |
| 3 | `h_ptm_nlm` | 2.6% | 4.8% | 0.0% | 2.06 | (same) | - | - |
| 4 | `h_nlf_ptm` | 4.3% | 7.4% | 0.0% | 2.08 | `h_frf_ptm` | 1.8% | 16.7% |
| 5 | `h_frf_hif` | 2.6% | 5.4% | 0.0% | 2.31 | (same) | - | - |
| 6 | `h_nem_chf` | 3.4% | 6.8% | 0.0% | 1.60 | `h_frm_chf` | 0.0% | 3.3% |
| 7 | `h_nef_cam` | 7.0% | 9.7% | 0.0% | 1.96 | `h_frm_cam` | 5.8% | 10.0% |
| 8 | `x_ptf_frf_nef` | 8.0% | 8.0% | 0.0% | 2.44 | `h_arm_ptf` | 5.1% | 3.3% |
| 9 | `h_ptf_dem` | 6.2% | 9.4% | 0.0% | 2.34 | `h_frf_dem` | 4.3% | 10.0% |
| 10 | `h_frf_him` | 3.7% | 6.1% | 0.0% | 1.74 | (same) | - | - |
| 11 | `h_itf_nlf` | 3.7% | 5.2% | 0.0% | 2.66 | `h_frm_nlf` | 0.0% | 10.0% |
| 12 | `h_frf_arm` | 2.7% | 3.5% | 0.0% | 2.46 | `h_itf_arm` | 0.0% | 0.0% |
| 13 | `h_ptf_itm` | 4.7% | 7.0% | 0.0% | 2.05 | `h_frf_itm` | 4.3% | 6.7% |
| 14 | `x_itf_frm_nem` | 4.7% | 5.6% | 0.0% | 2.42 | `h_frm_itf` | 2.6% | 3.3% |
| 15 | `x_caf_chf_def_esm` | 7.8% | 10.7% | 0.0% | 1.99 | `h_frm_caf` | 1.2% | 3.3% |
| 16 | `x_frm_itf_itm_cam` | 1.2% | 2.8% | 0.0% | 2.54 | `fr_male` | 0.0% | 0.0% |
| 17 | `neutral_female` | 6.0% | 10.2% | 0.0% | 1.64 | (same) | - | - |
| 18 | `h_itf_def` | 2.6% | 6.9% | 0.0% | 2.65 | `h_frm_def` | 1.2% | 3.3% |
| 19 | `neutral_male` | 4.9% | 7.7% | 0.0% | 2.07 | `h_ptf_nem` | 4.8% | 0.0% |
| 20 | `h_ptf_esf` | 3.9% | 7.1% | 0.0% | 2.00 | `h_ptm_esf` | 3.1% | 0.0% |
