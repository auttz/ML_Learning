import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

data = pd.read_csv("C:/Users/Admin/Downloads/Titanic-Dataset.csv")
#print(data.isnull().sum()) ลบแถวที่มีค่า missing value
##data = data.dropna()
#print(data[data["Age"] > 30]) # คัดกรอง data ที่อายุมากกว่า 30
#print(data.describe()) # ค่าสถิติพื้นฐาน (mean std min max)
#ลบ Feature Cabin
#data = data.drop(columns=["Cabin"])
#เติม mean ค่าเฉลี่ยนลงไปใน missing value feature Age  
age_imputer = SimpleImputer(strategy="mean")
data["Age"] = age_imputer.fit_transform(data[["Age"]]).ravel()  
#เติมด้วยคำที่พบบ่อย ลงใน missing value Embarked
embarked_imputer = SimpleImputer(strategy="most_frequent")
data["Embarked"] = embarked_imputer.fit_transform(data[["Embarked"]]).ravel()
#เลือก feature/input
features = ["Pclass", "Sex", "Age", "Fare", "Embarked"]
#Feature สิ่งที่ใช้ในการทำนาย
passenger_features = data[features]
#Target สิ่งที่อยากทำนาย
survival_status = data["Survived"]

X_train,X_test,Y_train,Y_test = train_test_split(passenger_features,survival_status,test_size=0.2,random_state=42)

num_features = ["Age", "Fare"]
cat_features = ["Sex", "Embarked"]

num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_features),
    ("cat", cat_transformer, cat_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# เทรนโมเดล
model.fit(X_train, Y_train)

# ทำนาย
y_pred = model.predict(X_test)

# ประเมินผล
print("Accuracy:", accuracy_score(Y_test, y_pred))
print(classification_report(Y_test, y_pred))


