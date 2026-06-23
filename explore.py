import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
df=pd.read_csv("diabetes.csv")
x=df.drop("Outcome",axis=1)
y=df["Outcome"]
x_train,x_test,y_train,y_test=train_test_split(
    x,y,test_size=0.2,random_state=42
)
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)
models={
    "Logistic Regression":LogisticRegression(),
    "Decision Tree":DecisionTreeClassifier(),
    "Random Forest":RandomForestClassifier(),
    "SVM":SVC()
}
for name,model in models.items():
    model.fit(x_train,y_train)
    pred=model.predict(x_test)
    acc=accuracy_score(y_test,pred)
    print(f"{name}:{acc:.4f}")
names=["Logistic Regression","Decision Tree","Random Forest","SVM"]
scores=[0.7532,0.7532,0.7403,0.7338]
plt.figure(figsize=(8,5))
plt.bar(names,scores)
plt.ylabel("Accuracy")
plt.title("Model Comparision")
plt.xticks(rotation=15)
plt.show()