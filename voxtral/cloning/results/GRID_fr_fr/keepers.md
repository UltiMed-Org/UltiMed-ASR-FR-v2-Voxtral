# A6 keepers: one voice per speaker identity

Each shipped voice is a speaker. A6 did not add speakers (a hybrid sits at 0.86 cosine similarity to its acoustic donor), it added a way to make a speaker read French. This table takes the clearest representative of each identity.

Representative must score at most 15 pct median WER, and is chosen
by mean excess WER against each sentence's own difficulty (0 = as good as the
typical voice on that sentence, negative = better). Deepest tier: 30 takes.

| identity | keep | kind | own WER | kept WER | excess | takes |
|---|---|---|---|---|---|---|
| ar_male | h_frf_arm | hybrid | 3% | 3% | -5.5 | 30 |
| casual_female | h_frm_caf | hybrid | 8% | 1% | +0.4 | 30 |
| casual_male | h_nef_cam | hybrid | 9% | 7% | +0.8 | 30 |
| cheerful_female | h_nem_chf | hybrid | 5% | 3% | -2.2 | 30 |
| de_female | h_itf_def | hybrid | 5% | 3% | -2.1 | 30 |
| de_male | h_ptf_dem | hybrid | 7% | 6% | +0.5 | 30 |
| es_female | h_ptf_esf | hybrid | 6% | 4% | -1.9 | 30 |
| es_male | es_male | base | 6% | 6% | +1.6 | 30 |
| fr_female | x_frf_nlf_nem | mixn | 0% | 0% | -5.5 | 30 |
| fr_male | x_frm_itf_itm_cam | mixn | 0% | 1% | -6.1 | 30 |
| hi_female | h_frf_hif | hybrid | 5% | 3% | -3.6 | 30 |
| hi_male | h_frf_him | hybrid | 6% | 4% | -2.9 | 30 |
| it_female | x_itf_frm_nem | mixn | 4% | 5% | -3.4 | 30 |
| it_male | h_ptf_itm | hybrid | 7% | 5% | -2.0 | 30 |
| neutral_female | neutral_female | base | 6% | 6% | +1.2 | 30 |
| neutral_male | neutral_male | base | 5% | 5% | -1.2 | 30 |
| nl_female | h_itf_nlf | hybrid | 8% | 4% | -3.7 | 30 |
| nl_male | h_ptm_nlm | hybrid | 5% | 3% | -4.2 | 30 |
| pt_female | h_frm_ptf | hybrid | 8% | 5% | -1.6 | 30 |
| pt_male | h_nlf_ptm | hybrid | 7% | 4% | -1.6 | 30 |

**20 of 20 identities have a usable French voice.**

Use them straight from tts.py:

```
./tts.py -t "Bonjour." --voice h_frf_arm -o out.wav
```

The full set:

```
h_frf_arm h_frm_caf h_nef_cam h_nem_chf h_itf_def h_ptf_dem h_ptf_esf es_male x_frf_nlf_nem x_frm_itf_itm_cam h_frf_hif h_frf_him x_itf_frm_nem h_ptf_itm neutral_female neutral_male h_itf_nlf h_ptm_nlm h_frm_ptf h_nlf_ptm
```
