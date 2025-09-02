import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# โหลด dataset
data = load_breast_cancer()
X, y = data.data, data.target

# แบ่งข้อมูล train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# สร้างโมเดล XGBoost
model = xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss")

# ฝึกโมเดล
model.fit(X_train, y_train)

# ทำนายผล
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
