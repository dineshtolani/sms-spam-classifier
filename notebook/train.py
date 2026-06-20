import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

data = {
    "label": ["ham"]*5 + ["spam"]*5,
    "message": [
        "Hey, how are you?",
        "Let's meet for lunch tomorrow",
        "Can you pick up some groceries?",
        "Happy birthday!",
        "See you at the meeting",
        "WINNER! You've won a free iPhone! Click here: http://bit.ly/123",
        "Congratulations! You have been selected for a $1000 gift card",
        "URGENT: Your account has been compromised. Verify now: http://bit.ly/456",
        "Claim your free vacation now! Limited time offer!",
        "You've won the lottery! Send your bank details to claim"
    ]
}

df = pd.DataFrame(data)
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

model = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000)),
    ('clf', MultinomialNB())
])

X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label_num'], test_size=0.3, random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))

with open('/home/dinesh/Documents/sms-spam-classifier/api/model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model saved to api/model.pkl")
print(f"Test accuracy: {model.score(X_test, y_test):.2%}")
