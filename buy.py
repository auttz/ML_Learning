import numpy as np
from sklearn.linear_model import  LogisticRegression
#แยก features target
features = np.array([[15,5000],[18,12000],[26,18000],[30,20000],[32,35000],[8,0]])
target = np.array([0,1,1,1,1,0])
#สร้างโมเดล LogisticRegression
model = LogisticRegression()
#เทรนโมเดลด้วย training set
model.fit(features,target)
#ลองทำนายจาก test set ใหม่
features_test = np.array([[8,2000],[20,14000],[25,16000]])
target_test   = np.array([0,1,1]) 
predicted_model = model.predict(features_test)

#Accuracy ความแม่นยำของโมเดล
accuracy = model.score(features_test,target_test)
for age,result in zip(features_test,predicted_model):
    if result == 1:
        print(f'อายุ {age[0]} ตัดสินใจ ซื้อ')
    else:
        print(f'อายุ {age[0]} ตัดสินใจ ไม่ซื้อ')
print(f'ความแม่นยำของโมเดล: ',accuracy)