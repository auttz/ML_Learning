import numpy as np
from sklearn.linear_model import  LogisticRegression

# dataset (X = [ชั่วโมงอ่าน, ชั่วโมงนอน], y = ผลสอบ)
study_hours = np.array([[1,5],[2,4],[3,6],[4,6],[5,7],[4,5]])
score_test = np.array([0,0,0,1,1,0])
# สร้างโมเดลและฝึก
model = LogisticRegression()
model.fit(study_hours,score_test)
# ทำนาย input ใหม่
test_dataset = np.array([[2,7],[4,5],[5,7]])
predicted = model.predict(test_dataset)
# แสดงผล    
for data,result in zip(test_dataset,predicted):
    if result == 1:
        print(f"อ่าน {data[0]} ชม. นอน {data[1]} ชม. → สอบผ่าน")
    else:
        print(f"อ่าน {data[0]} ชม. นอน {data[1]} ชม. → สอบตก")