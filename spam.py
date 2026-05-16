from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Training data
emails = [
    "Win money now",
    "Claim your free prize",
    "Meeting at 5 PM",
    "Project submission tomorrow",
    "Congratulations you won lottery",
    "Let's study together"
]

labels = [1, 1, 0, 0, 1, 0]  
# 1 = Spam, 0 = Not Spam

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# Train model
model = MultinomialNB()
model.fit(X, labels)

# Test input
msg = input("Enter email message: ")

msg_vector = vectorizer.transform([msg])

prediction = model.predict(msg_vector)

if prediction[0] == 1:
    print("Spam Email")
else:
    print("Not Spam")