# FUTURE_ML_02 - Support Ticket Classification & Prioritization

## Project Overview

This project is an end-to-end NLP decision-support system for customer-support operations. It classifies ticket descriptions into support categories and predicts ticket priority (High, Medium, or Low) so that teams can route work faster and identify urgent issues earlier.

## Dataset

The project uses a customer-support ticket dataset with **8,469 rows** and **17 columns**. The pipeline automatically detected:

- Input text: `Ticket Description`
- Category label: `Ticket Type`
- Priority label: `Ticket Priority`

The data contains five ticket categories: Billing inquiry, Cancellation request, Product inquiry, Refund request, and Technical issue.

## Workflow

1. Inspect the CSV (`head`, shape, columns, `info`, missing values, and duplicates).
2. Remove duplicates and invalid inputs.
3. Clean text: lowercase, URL/HTML/punctuation/number removal, stopword removal, tokenization, and lemmatization with NLTK.
4. Generate EDA plots: category/priority distribution, ticket length, word frequency, word cloud, and correlation heatmap.
5. Create TF-IDF unigram and bigram features (`max_features=5000`).
6. Split data 80/20 using `random_state=42`.
7. Train and compare four classifiers.
8. Export test-set predictions and visual evaluation evidence.

## Model Comparison

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Random Forest | **22.02%** | 22.00% | 22.02% | 22.00% |
| Logistic Regression | 20.96% | 20.97% | 20.96% | 20.96% |
| Multinomial Naive Bayes | 20.43% | 20.39% | 20.43% | 20.27% |
| Linear SVM | 19.60% | 19.60% | 19.60% | 19.59% |

**Selected category model:** Random Forest

**Priority classifier accuracy:** 26.86%

## Key Insight

The relatively low category accuracy is a genuine dataset limitation, not a hidden error: many ticket descriptions are highly similar templates and contain the literal placeholder `{product_purchased}`. That leaves limited category-specific language for a text-only classifier. In a production setting, category performance can improve by using the ticket subject, product, channel, and customer history as additional features, then collecting richer human-written ticket text.

## Results

- `images/` contains all EDA figures and a confusion matrix for every model.
- `outputs/model_comparison.csv` contains the exact metric table.
- `outputs/predictions.csv` contains 1,694 held-out ticket predictions with actual category, predicted category, and predicted priority.

## How to Run

```powershell
py -3.14 -m pip install -r requirements.txt
py -3.14 support_ticket_classifier.py
```

The first run downloads the small NLTK language resources required for preprocessing.

## Predict a New Ticket

```python
from support_ticket_classifier import run_pipeline

predictor, comparison = run_pipeline()
predictor.predict_ticket("My internet connection is extremely slow.")
```

## Future Improvements

- Combine `Ticket Subject` and description instead of using description alone.
- Add product, channel, and customer-context features.
- Tune hyperparameters using cross-validation.
- Add confidence thresholds and human escalation for uncertain tickets.
- Deploy the trained pipeline behind a monitored API.

## GitHub Commands

```powershell
git init
git add .
git commit -m "Completed Task 2"
git branch -M main
git remote add origin <repository-url>
git push -u origin main
```
