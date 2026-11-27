import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Small illustrative examples only; not a factual news database.
SAMPLES = [
    ("The city council published its annual budget report on the official website", "Likely Reliable"),
    ("The weather department issued a public rain warning for the coastal districts", "Likely Reliable"),
    ("The university announced examination dates in a notice on its website", "Likely Reliable"),
    ("The health department released its monthly vaccination figures", "Likely Reliable"),
    ("The railway authority announced a revised timetable for selected trains", "Likely Reliable"),
    ("The government published the new policy document for public review", "Likely Reliable"),
    ("Scientists shared their research findings in a peer reviewed journal", "Likely Reliable"),
    ("The local administration opened a public helpline for flood assistance", "Likely Reliable"),
    ("Officials confirmed the school holiday through an official circular", "Likely Reliable"),
    ("The company released its quarterly results in a regulatory filing", "Likely Reliable"),
    ("SHOCKING secret cure discovered and doctors do not want you to know", "Suspicious Pattern"),
    ("Forward this message to everyone or your account will be deleted tonight", "Suspicious Pattern"),
    ("A celebrity gives free money to everyone who clicks this secret link", "Suspicious Pattern"),
    ("Miracle treatment guarantees instant results with absolutely no risk", "Suspicious Pattern"),
    ("Breaking secret message says the entire internet will shut down tomorrow", "Suspicious Pattern"),
    ("You will become rich overnight with this unbelievable hidden trick", "Suspicious Pattern"),
    ("Share immediately before this unbelievable news is removed forever", "Suspicious Pattern"),
    ("One strange food cures every disease according to an unnamed expert", "Suspicious Pattern"),
    ("Click this unknown link now to claim your guaranteed prize", "Suspicious Pattern"),
    ("Secret plan exposed with no evidence and unbelievable claims", "Suspicious Pattern"),
]

def clean_text(text):
    return re.sub(r"[^a-zA-Z ]", " ", text.lower())

def train_demo_model():
    texts = [clean_text(x[0]) for x in SAMPLES]
    labels = [x[1] for x in SAMPLES]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.25, random_state=42, stratify=labels
    )
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, vectorizer, accuracy
