
import pandas as pd
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

mydata = pd.read_csv("titanic.csv")

le = LabelEncoder()
mydata["Sex_encoded"] = le.fit_transform(mydata[["Sex"]])
sex_classes = le.classes_
le = LabelEncoder()
mydata["Embarked_encoded"] = le.fit_transform(mydata[["Embarked"]])
embarked_classes = le.classes_

x = mydata[["Pclass", "Sex_encoded", "SibSp", "Parch", "Fare", "Embarked_encoded"]]
y = mydata["Survived"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

model = knn.KNeighborsClassifier(n_neighbors=2)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

print("Accuracy sccore =", accuracy_score(y_test, y_pred))
print("Accuracy score in percentage =", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

pc = float(input("Enter the Pclass: "))
se = input("Enter the Sex: ")
ss = float(input("Enter the SibSp: "))
pa = float(input("Enter the Parch: "))
fa = float(input("Enter the Fare: "))
em = input("Enter the Embarked: ")

sex_encoded = list(sex_classes).index(se)
embarked_encoded = list(embarked_classes).index(em)

res = model.predict([[pc, sex_encoded, ss, pa, fa, embarked_encoded]])

if res[0] == 0:
    print("Died")
else:
    print("Survived")

   

#Pclass: 3

#Sex: male

#SibSp: 1

#Parch: 0

#Fare: 7.25

#Embarked: S