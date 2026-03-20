# %%
#importing Necessary Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# %%
insurance_data = pd.read_csv('insurance.csv')

# %%
insurance_data.head()

# %%
insurance_data.info()

# %%
insurance_data.describe()

# %%
insurance_data.shape

# %%
insurance_data.isnull().sum()

# %%
#Data Distribution for Numerical Column - Age
sns.set()
plt.figure(figsize=(6,6))
sns.displot(insurance_data['age'])
plt.show()

# %%
insurance_data['age'].value_counts()

# %%
#Data Distribution for Numerical Column - BMI
sns.set()
plt.figure(figsize=(6,6))
sns.displot(insurance_data['bmi'])
plt.show()

# %%
#Data Distribution for Numerical Column - children
sns.set()
plt.figure(figsize=(6,6))
sns.displot(insurance_data['children'])
plt.show()

# %%
#Column charts for Categorical Column - sex
sns.set()
plt.figure(figsize=(6,6))
sns.countplot(x= insurance_data['sex'], data = insurance_data)
plt.show()

# %%
insurance_data['sex'].value_counts()

# %%
#Column charts for Categorical Column - smoker
sns.set()
plt.figure(figsize=(6,6))
sns.countplot(x= insurance_data['smoker'], data = insurance_data)
plt.show()

# %%
#Column charts for Categorical Column - region
sns.set()
plt.figure(figsize=(6,6))
sns.countplot(x= insurance_data['region'], data = insurance_data)
plt.show()

# %%
insurance_data['region'].value_counts()

# %%
insurance_data

# %%
#Converting Categorical Columns into Numerical Columns

insurance_data.replace({'sex':{'female':0, 'male':1}}, inplace=True)

insurance_data.replace({'smoker':{'no':0, 'yes':1}}, inplace=True)

insurance_data.replace({'region':{'southeast':0, 'southwest':1, 'northeast':2, 'northwest':3}}, inplace=True)

# %%
insurance_data

# %%
input_data = insurance_data.drop(columns='charges')
output_data = insurance_data['charges']

# %%
input_data

# %%
output_data

# %%
input_train_data, input_test_data, output_train_data, output_test_data = train_test_split(input_data, output_data, test_size=0.2)

# %%
print(input_data.shape, input_train_data.shape, input_test_data.shape)

# %%
print(output_data.shape, output_train_data.shape, output_test_data.shape)

# %%
#Model Creation 

model = RandomForestRegressor(n_estimators=100, max_depth=7)

# %%
#Training Model

model.fit(input_train_data, output_train_data)

# %%
#predicting values with Test Dataset

test_data_predictions = model.predict(input_test_data) 

# %%
#Evaluating Model

from sklearn.metrics import r2_score

# %%
r2_score(test_data_predictions,output_test_data)

# %%
#age	sex	bmi	children	smoker	region
input_data = (35, 1,35, 1, 0, 0)
input_data_array = np.asarray(input_data)
input_data_array = input_data_array.reshape(1,-1)

# %%
insurance_premium = model.predict(input_data_array)

# %%
insurance_premium[0]

# %%
import pickle as pkl

# %%
pkl.dump(model, open('MIPML.pkl','wb'))

# %%



