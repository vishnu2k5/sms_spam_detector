import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

class TextPreprocessor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def load_and_process(self):
        try:
            # Load Data
            df = pd.read_csv(self.data_path, encoding='latin-1')
            
            # Clean Data
            df = df[['v1', 'v2']]
            df.rename(columns={'v1': 'label', 'v2': 'message'}, inplace=True)
            df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
            
            # TF-IDF Vectorization (The "Build it yourself" logic for features)
            X = self.vectorizer.fit_transform(df['message'])
            y = df['label_num']
            
            # Split Data
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            return True, "Data Loaded Successfully"
        except Exception as e:
            return False, str(e)

    def transform_text(self, text):
        """Converts raw text input into the TF-IDF format the models understand"""
        return self.vectorizer.transform([text])