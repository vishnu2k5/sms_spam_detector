from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

class NaiveBayesModel:
    def __init__(self):
        self.model = MultinomialNB()
        self.name = "Naive Bayes"
        self.accuracy = 0.0

    def train(self, X_train, y_train, X_test, y_test):
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, preds)

    def predict(self, input_vector):
        prediction = self.model.predict(input_vector)[0]
        prob = self.model.predict_proba(input_vector)[0]
        return prediction, prob
    