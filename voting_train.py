# Liberies
import pandas as pd
import numpy as np
import pickle
# sk-learn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# model
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble import AdaBoostClassifier, VotingClassifier, StackingClassifier


from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score, precision_score, f1_score

df = pd.read_csv("./loan_approval_dataset.csv")

# Data Preprocessing
df.columns = df.columns.str.replace(" ", "")
if "loan_id" in df.columns:
    df.drop("loan_id", axis=1, inplace=True)

X = df.drop("loan_status", axis=1)
y = df["loan_status"]

numeric_features = X.select_dtypes(include = ['int64','float64']).columns
categorical_features = X.select_dtypes(include = ['object']).columns

num_transfer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

cat_transfer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder( handle_unknown="ignore"))
])

# combine
preprocessor = ColumnTransformer(
    transformers=[
        ("num",num_transfer,numeric_features),
        ("cat",cat_transfer,categorical_features)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42, stratify=y)

# Base Learner
log_reg = LogisticRegression(random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
ada = AdaBoostClassifier(n_estimators=100,random_state=42)

# voting
voting = VotingClassifier(
    estimators=[
        ("log_reg", log_reg),
        ("rf", rf),
        ("gb", gb),
        ("ada", ada)
    ],
    voting="hard"
)


final_pipe = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", voting)
    ]
)

final_pipe.fit(X_train,y_train)
y_final_pred = final_pipe.predict(X_test)

accuracy = accuracy_score(y_test,y_final_pred)
recall = recall_score(y_test, y_final_pred, pos_label=' Approved')
precision = precision_score(y_test, y_final_pred, pos_label=' Approved')
f1 = f1_score(y_test, y_final_pred, pos_label=' Approved')
print("Accuracy:", accuracy)
  
  
with open('loan_approval_model.pkl', 'wb') as file:
    pickle.dump(final_pipe, file)