<div align="center">

# 🧠 Deep Learning Projects

### Two artificial neural networks, two very different problems: recommending movies and forecasting gold-market risk

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)

</div>

---

| Project | Task | Data | Notebook |
|---|---|---|---|
| 🎬 [Movie Recommendation Scoring Model](#-movie-recommendation-scoring-model) | Predict a user's 1–5 rating for a movie | MovieLens 100K | `Group3DL_3.ipynb` |
| 🪙 [Gold Volatility Prediction](#-gold-volatility-prediction) | Forecast next-5-day gold volatility | Yahoo Finance + FRED, 2005–2026 | `gold_volatility_ann.ipynb` |

---

## 🎬 Movie Recommendation Scoring Model

*Team project (Group 3) — Deep Learning unit, Tuwaiq Academy*

### Problem
No one can review every movie in a catalog. This ANN learns from past user–movie ratings to predict how much a user will like a movie they haven't seen, so the highest-scoring ones can be recommended.

### Data
**MovieLens 100K** (GroupLens): 100,000 ratings from **943 users** on **1,682 movies**, split 80% train / 10% validation / 10% test.

### Model

```mermaid
flowchart LR
    U[User ID] --> UE[User embedding]
    M[Movie ID] --> ME[Movie embedding]
    UE & ME --> C[Concatenate]
    C --> D1[Dense + ReLU<br/>Dropout · L2]
    D1 --> D2[Dense + ReLU<br/>Dropout · L2]
    D2 --> O[Predicted rating 1–5]
```

Trained with Adam, MSE loss and early stopping. Each team member tuned their own configuration on the same split.

### Results

| Model | RMSE ↓ | MAE ↓ | ROC-AUC (liked) ↑ |
|---|---:|---:|---:|
| Global average | 1.1202 | 0.9399 | 0.5000 |
| Movie average | 1.0158 | 0.8106 | 0.7135 |
| Base ANN | 0.9393 | 0.7474 | 0.7688 |
| Shaden | **0.9205** | 0.7261 | 0.7820 |
| **Raghad** (emb 48 · 96 units · dropout 0.3) | 0.9211 | **0.7246** | **0.7823** |
| Norah | 0.9240 | 0.7270 | 0.7799 |
| Basma | 0.9307 | 0.7346 | 0.7728 |
| Rawan | 0.9502 | 0.7573 | 0.7626 |

*ROC-AUC treats ratings of 4–5 as "liked".* Every tuned ANN beat the average-rating baselines; Raghad's configuration achieved the **lowest MAE and highest ROC-AUC** of the team.

The trained model and ID mappings are saved and reloaded to predict a rating or recommend unseen movies for any user.

**Limitations:** cold start for new users/movies; uses only IDs and ratings (no genres or descriptions); MovieLens 100K is small and dated.

---

## 🪙 Gold Volatility Prediction

### Problem
Gold can move sharply during financial uncertainty. Instead of guessing the direction, this ANN predicts the **size** of upcoming moves: the standard deviation of gold's daily returns over the **next five trading days** (a regression task).

### Data
Daily data from **January 2005 to November 2026** (5,502 aligned days → 5,477 labeled rows, **22 features**):
- **Yahoo Finance:** gold, silver and oil futures, US Dollar Index, 10-year Treasury yield, VIX
- **FRED:** 10-year real yield and breakeven inflation expectations (shifted one day for publication delay)

### Approach
1. **Feature engineering:** recent gold returns and their absolute values, 10- and 20-day volatility, VIX, other-market changes, real yields and inflation expectations.
2. **Chronological split:** ~70 / 15 / 15 with a 5-day gap at each boundary to prevent target leakage; scaler fit on training data only.
3. **ANN:** `Dense(64, ReLU, L2) → Dropout → Dense(32, ReLU, L2) → Dropout → Dense(1)`, Adam + MSE, early stopping.
4. **Tuning:** four configurations compared on validation loss; the test set was kept for the final evaluation.

### Results

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| **ANN** | **0.408** | **0.623** | **0.223** |
| Last 20-day volatility | 0.447 | 0.684 | 0.065 |
| Last 10-day volatility | 0.461 | 0.708 | -0.002 |
| Training-set average | 0.483 | 0.726 | -0.054 |

The ANN beats every baseline on the held-out period. An R² of 0.223 shows real but limited predictive power — markets react to news no historical feature can see.

**Limitations:** forecasts volatility, not price; single recorded run; results depend on the market regime and the split. Educational project — **not financial advice**.

---

## Run the notebooks

```bash
pip install tensorflow keras-tuner pandas numpy scikit-learn matplotlib requests joblib jupyter
jupyter notebook
```

Both notebooks download their data automatically (MovieLens from GroupLens; market data from Yahoo Finance and FRED), so an internet connection is needed. Results may vary slightly when re-run.

---

<div align="center">
By <a href="https://github.com/RaghadQi1">Raghad Alqahtani</a> · Deep Learning unit, Tuwaiq Academy
</div>
