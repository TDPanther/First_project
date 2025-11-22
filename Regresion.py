# Logestic Regrassion
import pandas as pd
from sklearn.linear_model import LogisticRegression
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
DF=pd.read_csv("weather.csv")
#print(DF.head(3))
X=DF.drop(columns=['date', 'weather'])
Y=DF['weather']

X_train, X_test,Y_train,Y_test= train_test_split(X,Y,train_size=0.2,random_state=42)
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)
#print(X.head(3))
model=LogisticRegression(max_iter=1000)
model.fit(X_train_scaled,Y_train)
Y_pred= model.predict(X_test_scaled)
accuracy= accuracy_score(Y_test,Y_pred)
print("accuracy:", accuracy)
new_data=np.array([[5.1,5.4,6.9,8.5],[8.9,5.8,2.3,6.8]])
new_data_scaled=scaler.transform(new_data)
predictions=model.predict(new_data_scaled)
print("predictions",predictions)

#model.fit(X.values,Y)
#predictions=model.predict([[17.7	,6.4	,2.9	,6.5]])
#print(predictions)