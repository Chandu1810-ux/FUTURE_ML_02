"""Production-ready NLP pipeline for Future Interns Task 2."""
from __future__ import annotations

import html
import re
from pathlib import Path
from dataclasses import dataclass

import matplotlib

# Use a non-interactive backend so figures save reliably in Windows terminals.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from wordcloud import WordCloud

RANDOM_STATE, MAX_FEATURES = 42, 5000
PRIORITY_RULES = {"High": ["urgent", "critical", "immediately", "asap", "failed", "server down", "payment failed"], "Medium": ["delay", "slow", "issue", "problem", "cannot"], "Low": ["information", "question", "request", "feature", "suggestion"]}


def ensure_nltk() -> None:
    for path, name in [("corpora/stopwords", "stopwords"), ("corpora/wordnet", "wordnet"), ("corpora/omw-1.4", "omw-1.4")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def column_for(frame: pd.DataFrame, terms: list[str], required: bool = True) -> str | None:
    """Identify a schema column from common naming conventions."""
    norm = {col: re.sub(r"[^a-z0-9]", "", col.lower()) for col in frame.columns}
    for term in terms:
        key = re.sub(r"[^a-z0-9]", "", term.lower())
        exact = [col for col, value in norm.items() if value == key]
        if exact:
            return exact[0]
    for term in terms:
        key = re.sub(r"[^a-z0-9]", "", term.lower())
        partial = [col for col, value in norm.items() if key in value]
        if partial:
            return partial[0]
    if required:
        raise ValueError(f"Could not identify a column matching {terms}. Columns: {list(frame.columns)}")
    return None


def clean_text(value: object, stops: set[str], lemma: WordNetLemmatizer) -> str:
    text = html.unescape(str(value)).lower()
    text = re.sub(r"https?://\S+|www\.\S+|<[^>]*>|[^a-z\s]", " ", text)
    tokens = re.sub(r"\s+", " ", text).strip().split()
    return " ".join(lemma.lemmatize(word) for word in tokens if word not in stops)


def priority_rule(text: str) -> str:
    lowered = text.lower()
    for priority in ("High", "Medium", "Low"):
        if any(term in lowered for term in PRIORITY_RULES[priority]):
            return priority
    return "Low"


@dataclass
class TicketPredictor:
    vectorizer: TfidfVectorizer
    category_model: object
    category_encoder: LabelEncoder
    priority_model: object | None
    priority_encoder: LabelEncoder | None

    def predict_ticket(self, ticket_text: str) -> dict[str, str]:
        """Predict category and High/Medium/Low priority for new ticket text."""
        if not isinstance(ticket_text, str) or not ticket_text.strip():
            raise ValueError("ticket_text must be a non-empty string.")
        ensure_nltk()
        text = clean_text(ticket_text, set(stopwords.words("english")), WordNetLemmatizer())
        features = self.vectorizer.transform([text])
        category = self.category_encoder.inverse_transform(self.category_model.predict(features))[0]
        if self.priority_model is not None and self.priority_encoder is not None:
            priority = self.priority_encoder.inverse_transform(self.priority_model.predict(features))[0]
        else:
            priority = priority_rule(ticket_text)
        return {"Predicted Category": category, "Predicted Priority": priority}


def inspect_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}. Add customer_support_ticket.csv to dataset/.")
    frame = pd.read_csv(path)
    print("\nHEAD\n", frame.head())
    print("\nSHAPE:", frame.shape, "\nCOLUMNS:", frame.columns.tolist())
    print("\nINFO")
    frame.info()
    print("\nMISSING VALUES\n", frame.isna().sum())
    print("\nDUPLICATE ROWS:", frame.duplicated().sum())
    return frame


def save_plot(filename: str, images: Path) -> None:
    plt.tight_layout(); plt.savefig(images / filename, dpi=180, bbox_inches="tight"); plt.close()


def eda(data: pd.DataFrame, category: str, priority: str | None, images: Path) -> None:
    images.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    for col, file, title in [(category, "category_distribution.png", "Category Distribution"), (priority, "priority_distribution.png", "Priority Distribution")]:
        if col:
            plt.figure(figsize=(10, 5)); sns.countplot(data=data, y=col, order=data[col].value_counts().index, hue=col, legend=False, palette="viridis")
            plt.title(title); plt.xlabel("Tickets"); save_plot(file, images)
    plt.figure(figsize=(9, 5)); sns.histplot(data["ticket_length"], bins=30, kde=True); plt.title("Ticket Length Distribution"); plt.xlabel("Tokens"); save_plot("ticket_length_distribution.png", images)
    words = " ".join(data["cleaned_text"])
    freq = pd.Series(words.split()).value_counts().head(20).sort_values()
    plt.figure(figsize=(9, 7)); freq.plot.barh(color="#3679b8"); plt.title("Top 20 Word Frequencies"); save_plot("word_frequency.png", images)
    plt.figure(figsize=(11, 6)); plt.imshow(WordCloud(width=1200, height=600, background_color="white").generate(words)); plt.axis("off"); plt.title("Support Ticket Word Cloud"); save_plot("wordcloud.png", images)
    numeric = data.select_dtypes(include=np.number)
    if numeric.shape[1] >= 2:
        plt.figure(figsize=(7, 5)); sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1); plt.title("Correlation Heatmap"); save_plot("correlation_heatmap.png", images)


def evaluate(x_train, x_test, y_train, y_test, encoder: LabelEncoder, images: Path):
    models = {"Multinomial Naive Bayes": MultinomialNB(), "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), "Linear SVM": LinearSVC(random_state=RANDOM_STATE), "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced")}
    results, trained = [], {}
    labels = list(range(len(encoder.classes_)))
    for name, model in models.items():
        model.fit(x_train, y_train); pred = model.predict(x_test)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
        accuracy = accuracy_score(y_test, pred)
        print(f"\n{'=' * 65}\n{name}\nAccuracy: {accuracy:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
        print(classification_report(y_test, pred, target_names=encoder.classes_, zero_division=0))
        plt.figure(figsize=(8, 6)); sns.heatmap(confusion_matrix(y_test, pred, labels=labels), annot=True, fmt="d", cmap="Blues", xticklabels=encoder.classes_, yticklabels=encoder.classes_)
        plt.title(f"Confusion Matrix: {name}"); plt.xlabel("Predicted"); plt.ylabel("Actual"); save_plot("confusion_matrix_" + re.sub(r"\W+", "_", name.lower()).strip("_") + ".png", images)
        results.append({"Model": name, "Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1-score": f1}); trained[name] = model
    return trained, pd.DataFrame(results).sort_values("Accuracy", ascending=False).reset_index(drop=True)


def run_pipeline(project_dir: str | Path = Path(__file__).parent) -> tuple[TicketPredictor, pd.DataFrame]:
    """Execute full inspection, NLP, EDA, evaluation, and prediction export."""
    root = Path(project_dir); images, outputs = root / "images", root / "outputs"; outputs.mkdir(exist_ok=True)
    raw = inspect_data(root / "dataset" / "customer_support_ticket.csv")
    text = column_for(raw, ["ticket text", "ticket description", "description", "message", "text", "ticket"])
    category = column_for(raw, ["category", "ticket type", "issue type", "classification", "label"])
    priority = column_for(raw, ["priority", "urgency", "severity", "importance"], False)
    if text == category: raise ValueError("Text and category columns cannot be the same.")
    data = raw.drop_duplicates().dropna(subset=[text, category]).copy()
    data[text], data[category] = data[text].astype(str).str.strip(), data[category].astype(str).str.strip()
    data = data[(data[text] != "") & (data[category] != "")]
    if priority: data[priority] = data[priority].fillna("Low").astype(str).str.strip()
    ensure_nltk(); stops, lemma = set(stopwords.words("english")), WordNetLemmatizer()
    data["cleaned_text"] = data[text].apply(clean_text, args=(stops, lemma)); data = data[data.cleaned_text.str.len() > 0].copy(); data["ticket_length"] = data.cleaned_text.str.split().str.len()
    if data[category].nunique() < 2 or data[category].value_counts().min() < 2: raise ValueError("Each of at least two category classes needs two or more rows.")
    print(f"\nDetected columns: text={text!r}, category={category!r}, priority={priority!r}")
    eda(data, category, priority, images)
    train, test = train_test_split(data, test_size=.20, random_state=RANDOM_STATE, stratify=data[category])
    vec = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2)); x_train, x_test = vec.fit_transform(train.cleaned_text), vec.transform(test.cleaned_text)
    category_encoder = LabelEncoder(); y_train = category_encoder.fit_transform(train[category]); y_test = category_encoder.transform(test[category])
    trained, comparison = evaluate(x_train, x_test, y_train, y_test, category_encoder, images); comparison.to_csv(outputs / "model_comparison.csv", index=False)
    priority_model = priority_encoder = None
    if priority and train[priority].nunique() >= 2:
        priority_encoder = LabelEncoder(); priority_model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE); priority_model.fit(x_train, priority_encoder.fit_transform(train[priority]))
        print("Priority classifier accuracy:", round(accuracy_score(priority_encoder.transform(test[priority]), priority_model.predict(x_test)), 4))
    best = comparison.iloc[0]["Model"]; predictor = TicketPredictor(vec, trained[best], category_encoder, priority_model, priority_encoder)
    predicted_categories = category_encoder.inverse_transform(trained[best].predict(x_test))
    if priority_model is not None and priority_encoder is not None:
        predicted_priorities = priority_encoder.inverse_transform(priority_model.predict(x_test))
    else:
        predicted_priorities = [priority_rule(ticket) for ticket in test[text]]
    pd.DataFrame({"Ticket": test[text].values, "Actual Category": test[category].values, "Predicted Category": predicted_categories, "Priority": predicted_priorities}).to_csv(outputs / "predictions.csv", index=False)
    print("\nBest category model:", best); return predictor, comparison


if __name__ == "__main__":
    try: run_pipeline()
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error: print("Pipeline could not complete:", error)
