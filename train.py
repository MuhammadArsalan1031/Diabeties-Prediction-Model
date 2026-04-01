import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Load Dataset
print("Loading dataset...")
df = pd.read_csv('diabetes.csv')

# 2. Data Preprocessing
print("Preprocessing data...")

# Handling categorical columns
# Gender: Male -> 1, Female -> 0
df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

# Smoking History Mapping
smoking_mapping = {
    'never': 0,
    'no_info': 1,
    'former': 2,
    'current': 3,
    'ever': 4,
    'not current': 5
}
df['smoking_history'] = df['smoking_history'].map(smoking_mapping)

# Check for missing values (though this dataset is small/clean)
df = df.dropna()

# 3. Split Dataset
X = df.drop('diabetes', axis=1)
y = df['diabetes']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model Training
print("Training Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Model Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("Confusion Matrix:")
print(conf_matrix)

# 6. Save Model
print("Saving model to model.pkl...")
joblib.dump(model, 'model.pkl')
print("Model saved successfully!")
