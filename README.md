# The Do-No-Harm Contract: Towards Modular Updating in Machine Learning Pipelines

This repository has the code and data of the experiments of the paper (Sections 1 and 6, Appendix H).

The paper asks when a forecasting team can replace its probabilistic forecast $F_1$ by a new one $F_2$ without
harming any downstream user, when it knows neither the users nor their side information. The answer is the
*do-no-harm contract* $F_2=\mathcal L(W\mid F_1,F_2,Z)$. The paper gives three tools for it:

- a split test that can **reject** an update;
- a **correction** $F_3=\hat g(F_1,F_2)$ for a rejected update;
- **certificates** for restricted classes of users.

The experiments illustrate these three tools.

## Folder structure

```
.
├── figures/                figures included in the paper (written by experiments/plots.py)
├── requirements.txt        Python dependencies
└── experiments/
    ├── common.py           shared code: outcome bins, users, bounds, rejection test, certificates, bootstrap, plot style
    ├── synth.py            semi-synthetic generator (scenarios S0–S3, exact posteriors)
    ├── fetch_data.py       download ERA5 temperature + RTE consumption      -> data/{cities,era5,rte_daily}.csv
    ├── fit_mechanism.py    fit the consumption–temperature mechanism      -> results/mechanism.json
    ├── check_identity.py   sanity checks of the generator and of the contract theorem (prints only)
    ├── exp1_reject.py      level and power of the rejection test          -> results/exp1_reject.json
    ├── exp2_harm.py        harm of the users, corrected forecast F3       -> results/exp2_harm.json
    ├── exp3_certify.py     certificates for three classes                 -> results/exp3_certify.json
    ├── fetch_rain.py       download rain probabilities + ERA5 precipitation -> data/rain.csv
    ├── exp5_rain.py        real probability-of-rain forecasts             -> results/rain.json
    ├── plots.py            all figures, from results/*.json               -> figures/*.pdf
    ├── data/               cached downloads (CSV)
    └── results/            cached experiment outputs (JSON)
```

## Experiments

| Script | Paper | What it shows | Runtime (laptop, approx.) |
|---|---|---|---|
| `exp1_reject.py` | §6.2, `fig_reject.pdf` | The test never rejects when the contract holds. Its power goes to one under the three violations, and the empirical-Bernstein threshold needs far fewer samples than Hoeffding. | ~1 h (6 cores) |
| `exp2_harm.py` | §6.2, `fig_harm.pdf` | Which of the three electricity users each update harms. A forgetting update can improve the Brier score while harming every user. The fitted pool $F_3$ improves on $F_1$ in every scenario. | ~15 min |
| `exp3_certify.py` | §6.3, `fig_certify.pdf` | Certified slack vs $n$ for the threshold, linear and Gaussian-RKHS classes, with both bounds, plus coverage over 300 repetitions. | ~1 h |
| `exp5_rain.py` | §1 and §6.4, `fig_rain_intro.pdf`, `fig_rain.pdf` | Real GFS / ECMWF / ICON rain probabilities. A harmful switch (A, to ICON) is rejected and repaired, a harmless switch (B, to ECMWF) is rejected, and a stacked update (C) passes and is certified for all cost–loss users. `fig_rain_intro.pdf` is the motivating example of the introduction: the same three panels, without the reliability diagram and the certificates. | ~1 min |

The two settings are as follows.

**Semi-synthetic (§6.1–6.3).** The outcome is the daily mean temperature in 16 bins of 2 °C. Forecasts are exact
Gaussian posteriors of noisy model signals, so $\Gamma_{12}=\mathcal L(W\mid F_1,F_2)$ and every risk are known
exactly. The downstream users act on French electricity consumption, through a heating/cooling mechanism
fitted on RTE data:

- a load forecaster (squared loss);
- a peaker operator (commission or not, against a cold spell);
- a reserve sizer (95% quantile).

**Real data (§1 and §6.4).**
- *Outcome:* rain at noon (ERA5 ≥ 0.1 mm in the hour) in 30 French cities, May 2024 – October 2026.
- *Forecasts:* raw ensemble probabilities of three weather models, used as issued. The deployed forecast is raw GFS;
  the candidates are A (switch to raw ICON), B (switch to raw ECMWF) and C (logistic stacking of GFS and ECMWF).
- *Users:* all cost–loss users (protect at cost $C$ or lose $L$).
- *Protocol:* three folds by ISO week, with cross-fitting, and a bootstrap that resamples weeks.

## Reproducing

```bash
pip install -r requirements.txt
cd experiments
python fetch_data.py        # optional: data/ is cached
python fetch_rain.py        # optional: data/ is cached
python fit_mechanism.py
python exp1_reject.py       # each experiment writes results/*.json, which is also cached
python exp2_harm.py
python exp3_certify.py
python exp5_rain.py
python plots.py             # all figures -> ../figures/ (needs a LaTeX installation for the labels)
```

Run every script from `experiments/`. Seeds are fixed. `plots.py` alone rebuilds every figure from the cached
results in a few seconds.

## Data sources

- Forecasts and ERA5 reanalysis from [Open-Meteo](https://open-meteo.com) (Historical Forecast API and Archive API),
  under CC BY 4.0. ERA5 is produced by ECMWF / Copernicus Climate Change Service (Hersbach et al., 2020).
- French electricity consumption from RTE, via the [ODRE open-data portal](https://odre.opendatasoft.com)
  (dataset `consommation-quotidienne-brute`), under the Licence Ouverte / Etalab.

## Caveats

- The tests assume i.i.d. samples. City-days are dependent across cities and consecutive days, so on real data
  the thresholds are only indicative; the confidence intervals resample whole weeks.
- The Historical Forecast API stitches together the first hours of successive runs, so the real rain forecasts
  have short lead times.
- ERA5 is a ~30 km reanalysis, not a rain-gauge network. Part of the miscalibration common to the three models
  may come from the definition of the outcome.

## Citation

```bibtex
@article{benyamine2026donoharm,
  title   = {The Do-No-Harm Contract: Towards Modular Updating in Machine Learning Pipelines},
  author  = {Benyamine, Axel and Berta, Eug{\`e}ne and Durmus, Alain and Bach, Francis and Jordan, Michael I.},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The data in `experiments/data/` keep their own
licenses (see Data sources above).
