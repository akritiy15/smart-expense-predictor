import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import scipy.sparse as sp

def train_classification_models():
    """
    Trains classification models to predict expense Category
    using Description (text) and Amount (numeric).
    """
    # 1. Load Data
    df = pd.read_csv('dataset.csv')
    
    # Text cleaning: Convert to lowercase for better CountVectorizer matching
    df['Description'] = df['Description'].str.lower()
    
    # 2. Extract Features
    # Feature 1: Text Vectorization
    vectorizer = CountVectorizer()
    X_text = vectorizer.fit_transform(df['Description'])
    
    # Feature 2: Amount (Numeric)
    # Combine sparse text matrix with dense Amount column using scipy.sparse.hstack
    X_amount = df[['Amount']].values
    X_combined = sp.hstack((X_text, X_amount))
    
    # Target variable
    y = df['Category']
    
    # 3. Split Dataset (80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, random_state=42)
    
    # 4. Train Models
    # --- Decision Tree ---
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)
    dt_acc = accuracy_score(y_test, dt_pred)
    
    # --- Logistic Regression ---
    # max_iter is increased to prevent convergence warnings with numeric data
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)
    
    # --- Naive Bayes ---
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)
    nb_acc = accuracy_score(y_test, nb_pred)
    
    # 5. Evaluate and select best model
    accuracies = {
        'Decision Tree': dt_acc,
        'Logistic Regression': lr_acc,
        'Naive Bayes': nb_acc
    }
    
    best_model_name = max(accuracies, key=accuracies.get)
    models = {'Decision Tree': dt, 'Logistic Regression': lr, 'Naive Bayes': nb}
    best_model = models[best_model_name]
    
    return vectorizer, best_model_name, best_model, accuracies

def predict_category(description, amount, vectorizer, model):
    """
    Predicts category utilizing both user description and amount.
    """
    # Preprocess user input
    desc_clean = description.lower()
    X_text_input = vectorizer.transform([desc_clean])
    
    # Combine textual input with amount just like we did during training
    X_amount_input = [[amount]]
    X_combined_input = sp.hstack((X_text_input, X_amount_input))
    
    # Predict
    prediction = model.predict(X_combined_input)
    return prediction[0]

if __name__ == "__main__":
    v, b_name, b_model, accs = train_classification_models()
    print("Classifiers Trained Successfully!")
    print("\n--- Model Accuracy Score Comparison ---")
    for name, ac in accs.items():
        print(f"{name} Accuracy: {ac*100:.2f}%")
        
    print(f"\nBest Classification Model: {b_name}")
