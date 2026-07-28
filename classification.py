import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
from sklearn.neighbors import KNeighborsClassifier

data = pd.read_csv("obesity.csv")

data["NObeyesdad"] = data["NObeyesdad"].map({
    "Insufficient_Weight": "low",
    "Normal_Weight": "normal",
    "Overweight_Level_I": "high",
    "Overweight_Level_II": "high",
    "Obesity_Type_I": "high",
    "Obesity_Type_II": "high",
    "Obesity_Type_III": "high"
})

features = data.drop(columns=["NObeyesdad"])
features = pd.get_dummies(features)
outcome = data["NObeyesdad"]

x_train, x_test, y_train, y_test = train_test_split(
    features, outcome, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=10000)
model.fit(x_train, y_train)

print(classification_report(y_test, model.predict(x_test)))

model2 = DecisionTreeClassifier()
model2.fit(x_train, y_train)

print(classification_report(y_test, model2.predict(x_test)))

model3 = [KNeighborsClassifier(n_neighbors=k) for k in [3, 5, 7 ,9]]
for model in model3:
    model.fit(x_train, y_train)
    valid_predict = model.predict(x_test)
    print(classification_report(y_test, valid_predict))