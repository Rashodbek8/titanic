# Titanic Survival Classifier

Predict passenger survival with Logistic Regression and a Decision Tree.

## Files
| File | What it does |
|---|---|
| `data/titanic.csv` | Dataset (891 passengers) |
| `preprocess.py` | Fills missing values, encodes Gender (0/1) and Embarked (one-hot) |
| `train.py` | EDA → train/test split → CV → trains both models → metrics, plots, saves `model.pkl` |
| `app.py` | Streamlit web app for the live demo |
| `plots/` | Confusion matrices, feature importance, decision tree, depth vs CV accuracy |

## Run
```bash
pip install -r requirements.txt
python train.py          # creates model.pkl and plots/
streamlit run app.py     # opens the app in the browser
```

## Deploy (Streamlit Community Cloud, free)
1. Push this folder (including `model.pkl`) to a public GitHub repo.
2. Go to share.streamlit.io → New app → pick the repo, main file `app.py` → Deploy.

## Results (test set, 179 passengers)
| Model | CV acc | Test acc | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression | 0.794 | 0.804 | 0.793 | 0.667 |
| Decision Tree (depth 4) | 0.819 | 0.788 | 0.844 | 0.551 |

Most important features: Gender, Pclass, Age.
