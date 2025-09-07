## 1.Importing essential libraries


```python
import numpy as np 
import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import roc_curve, roc_auc_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score

import warnings 
warnings.filterwarnings('ignore')

import pickle
```

## 2.Importing and understanding our dataset


```python
dataset=pd.read_csv("heart_disease_dataset.csv")
```


```python
type(dataset)
```




    pandas.core.frame.DataFrame



##### shape of dataset


```python
dataset.shape
```




    (1190, 12)



##### printing out a few columns


```python
dataset.head(5)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>age</th>
      <th>sex</th>
      <th>chest pain type</th>
      <th>resting bp s</th>
      <th>cholesterol</th>
      <th>fasting blood sugar</th>
      <th>resting ecg</th>
      <th>max heart rate</th>
      <th>exercise angina</th>
      <th>oldpeak</th>
      <th>ST slope</th>
      <th>target</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>40</td>
      <td>1</td>
      <td>2</td>
      <td>140</td>
      <td>289</td>
      <td>0</td>
      <td>0</td>
      <td>172</td>
      <td>0</td>
      <td>0.0</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>49</td>
      <td>0</td>
      <td>3</td>
      <td>160</td>
      <td>180</td>
      <td>0</td>
      <td>0</td>
      <td>156</td>
      <td>0</td>
      <td>1.0</td>
      <td>2</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>37</td>
      <td>1</td>
      <td>2</td>
      <td>130</td>
      <td>283</td>
      <td>0</td>
      <td>1</td>
      <td>98</td>
      <td>0</td>
      <td>0.0</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>48</td>
      <td>0</td>
      <td>4</td>
      <td>138</td>
      <td>214</td>
      <td>0</td>
      <td>0</td>
      <td>108</td>
      <td>1</td>
      <td>1.5</td>
      <td>2</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>54</td>
      <td>1</td>
      <td>3</td>
      <td>150</td>
      <td>195</td>
      <td>0</td>
      <td>0</td>
      <td>122</td>
      <td>0</td>
      <td>0.0</td>
      <td>1</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>




```python
dataset.sample(5)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>age</th>
      <th>sex</th>
      <th>chest pain type</th>
      <th>resting bp s</th>
      <th>cholesterol</th>
      <th>fasting blood sugar</th>
      <th>resting ecg</th>
      <th>max heart rate</th>
      <th>exercise angina</th>
      <th>oldpeak</th>
      <th>ST slope</th>
      <th>target</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>939</th>
      <td>44</td>
      <td>1</td>
      <td>4</td>
      <td>112</td>
      <td>290</td>
      <td>0</td>
      <td>2</td>
      <td>153</td>
      <td>0</td>
      <td>0.0</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>686</th>
      <td>47</td>
      <td>1</td>
      <td>3</td>
      <td>108</td>
      <td>243</td>
      <td>0</td>
      <td>0</td>
      <td>152</td>
      <td>0</td>
      <td>0.0</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>688</th>
      <td>57</td>
      <td>0</td>
      <td>4</td>
      <td>120</td>
      <td>354</td>
      <td>0</td>
      <td>0</td>
      <td>163</td>
      <td>1</td>
      <td>0.6</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>678</th>
      <td>51</td>
      <td>0</td>
      <td>4</td>
      <td>130</td>
      <td>305</td>
      <td>0</td>
      <td>0</td>
      <td>142</td>
      <td>1</td>
      <td>1.2</td>
      <td>2</td>
      <td>1</td>
    </tr>
    <tr>
      <th>365</th>
      <td>56</td>
      <td>1</td>
      <td>3</td>
      <td>120</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>97</td>
      <td>0</td>
      <td>0.0</td>
      <td>2</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>



##### Description


```python
dataset.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 1190 entries, 0 to 1189
    Data columns (total 12 columns):
     #   Column               Non-Null Count  Dtype  
    ---  ------               --------------  -----  
     0   age                  1190 non-null   int64  
     1   sex                  1190 non-null   int64  
     2   chest pain type      1190 non-null   int64  
     3   resting bp s         1190 non-null   int64  
     4   cholesterol          1190 non-null   int64  
     5   fasting blood sugar  1190 non-null   int64  
     6   resting ecg          1190 non-null   int64  
     7   max heart rate       1190 non-null   int64  
     8   exercise angina      1190 non-null   int64  
     9   oldpeak              1190 non-null   float64
     10  ST slope             1190 non-null   int64  
     11  target               1190 non-null   int64  
    dtypes: float64(1), int64(11)
    memory usage: 111.7 KB
    


```python
###luckily,we have no missing value
```

##### lets understand our column better:


```python
import pandas as pd

# Example: load dataset (replace with your path)
# dataset = pd.read_csv("heart.csv")

# Column descriptions for Heart Disease dataset
info = [
    "age",
    "1: male, 0: female",
    "chest pain type: 1 = typical angina, 2 = atypical angina, 3 = non-anginal pain, 4 = asymptomatic",
    "resting blood pressure",
    "serum cholesterol in mg/dl",
    "fasting blood sugar > 120 mg/dl (1 = true, 0 = false)",
    "resting electrocardiographic results (values: 0,1,2)",
    "maximum heart rate achieved",
    "exercise induced angina (1 = yes, 0 = no)",
    "oldpeak = ST depression induced by exercise relative to rest",
    "the slope of the peak exercise ST segment",
    "number of major vessels (0–3) colored by fluoroscopy",
    "thal: 3 = normal, 6 = fixed defect, 7 = reversible defect",
    "target: 1 = disease, 0 = no disease"
]

# ✅ Safer loop: zip ensures no IndexError if lengths differ
for col, desc in zip(dataset.columns, info):
    print(f"{col:20} --> {desc}")

# ✅ Debug: check if counts match
print("\nColumns in dataset:", len(dataset.columns))
print("Descriptions given :", len(info))

```

    age                  --> age
    sex                  --> 1: male, 0: female
    chest pain type      --> chest pain type: 1 = typical angina, 2 = atypical angina, 3 = non-anginal pain, 4 = asymptomatic
    resting bp s         --> resting blood pressure
    cholesterol          --> serum cholesterol in mg/dl
    fasting blood sugar  --> fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
    resting ecg          --> resting electrocardiographic results (values: 0,1,2)
    max heart rate       --> maximum heart rate achieved
    exercise angina      --> exercise induced angina (1 = yes, 0 = no)
    oldpeak              --> oldpeak = ST depression induced by exercise relative to rest
    ST slope             --> the slope of the peak exercise ST segment
    target               --> number of major vessels (0–3) colored by fluoroscopy
    
    Columns in dataset: 12
    Descriptions given : 14
    

##### Analysing the 'target' variable



```python

dataset['target'].describe()

```




    count    1190.000000
    mean        0.528571
    std         0.499393
    min         0.000000
    25%         0.000000
    50%         1.000000
    75%         1.000000
    max         1.000000
    Name: target, dtype: float64




```python
dataset['target'].unique()
```




    array([0, 1], dtype=int64)



##### Clearly, this is a classification problem, with the target variable having values '0' and '1'

#### Checking correlation between columns


```python
print(dataset.corr()["target"].abs().sort_values(ascending=False))
```

    target                 1.000000
    ST slope               0.505608
    exercise angina        0.481467
    chest pain type        0.460127
    max heart rate         0.413278
    oldpeak                0.398385
    sex                    0.311267
    age                    0.262029
    fasting blood sugar    0.216695
    cholesterol            0.198366
    resting bp s           0.121415
    resting ecg            0.073059
    Name: target, dtype: float64
    


```python
##This shows that most columns are moderately correlated with target, but 'fbs' is very weakly correlated.

```


```python
print(dataset.isnull().sum())
```

    age                    0
    sex                    0
    chest pain type        0
    resting bp s           0
    cholesterol            0
    fasting blood sugar    0
    resting ecg            0
    max heart rate         0
    exercise angina        0
    oldpeak                0
    ST slope               0
    target                 0
    dtype: int64
    


```python
print(dataset['target'].value_counts())
```

    target
    1    629
    0    561
    Name: count, dtype: int64
    


```python
print(dataset['sex'].value_counts(normalize=True)*100)

```

    sex
    1    76.386555
    0    23.613445
    Name: proportion, dtype: float64
    

## Exploratory Data Analysis(EDA)

#### Analysing the 'sex' feature


```python
dataset["sex"].unique()
```




    array([1, 0], dtype=int64)



##### We notice, that as expected, the 'sex' feature has 2 unique features


```python
sns.countplot(x="sex", data=dataset, palette=["orange", "skyblue"])
plt.xlabel("Sex (0 = Female, 1 = Male)")
plt.ylabel("Count")
plt.title("Count of Male vs Female")
plt.show()
```


    
![png](output_29_0.png)
    


##### We notice, that men are more likely to have heart problems than female


#### Analysing the 'Chest Pain Type' feature


```python
dataset["chest pain type"].unique()
```




    array([2, 3, 4, 1], dtype=int64)



..


```python
print(dataset.columns.tolist())

```

    ['age', 'sex', 'chest pain type', 'resting bp s', 'cholesterol', 'fasting blood sugar', 'resting ecg', 'max heart rate', 'exercise angina', 'oldpeak', 'ST slope', 'target']
    


```python
cp_labels = {
    1: "Typical Angina", 
    2: "Atypical Angina", 
    3: "Non-Anginal Pain", 
    4: "Asymptomatic"
}

dataset["Chest pain type"] = dataset["chest pain type"].map(cp_labels)

sns.countplot(x="chest pain type", data=dataset, palette="Set2")
plt.xticks(rotation=15)
plt.xlabel("Chest Pain Type")
plt.ylabel("Count")
plt.title("Distribution of Chest Pain Types")
plt.show()

```


    
![png](output_35_0.png)
    



```python
##### Type 1 (Typical Angina): Least likely to have heart disease.
##### Type 2 (Atypical Angina): Moderately likely to have heart disease.
##### Type 3 (Non-Anginal Pain): Higher chance of heart disease.
##### Type 4 (Asymptomatic): Most likely to have heart disease.
```

#### Analysing the FBS feature ('Fasting Blood Sugar')



```python

dataset["fasting blood sugar"].describe()
```




    count    1190.000000
    mean        0.213445
    std         0.409912
    min         0.000000
    25%         0.000000
    50%         0.000000
    75%         0.000000
    max         1.000000
    Name: fasting blood sugar, dtype: float64




```python

dataset["fasting blood sugar"].describe()*100
```




    count    119000.000000
    mean         21.344538
    std          40.991176
    min           0.000000
    25%           0.000000
    50%           0.000000
    75%           0.000000
    max         100.000000
    Name: fasting blood sugar, dtype: float64




```python

dataset["fasting blood sugar"].unique()
```




    array([0, 1], dtype=int64)




```python
# Replace 'target' with the actual column name in your dataset for heart disease outcome
sns.barplot(x="fasting blood sugar", y="target", data=dataset, palette="Set2")

plt.xlabel("fasting blood sugar (0 = Normal, 1 = >120 mg/dl)")
plt.ylabel("Probability of Heart Disease")
plt.title("Relation between FBS and Heart Disease")
plt.show()
```


    
![png](output_41_0.png)
    


..

#### Analysing the resting ecg feature


```python
dataset["resting ecg"].unique()

```




    array([0, 1, 2], dtype=int64)




```python
sns.barplot(x="resting ecg", y="target", data=dataset)
plt.show()

```


    
![png](output_45_0.png)
    


...


#### Analysing the 'exang' feature


```python
dataset["exercise angina"].unique()
```




    array([0, 1], dtype=int64)




```python
sns.barplot(x="exercise angina",y="target", data=dataset)
plt.show()
```


    
![png](output_49_0.png)
    


...

#### Analysing the Slope feature


```python

dataset["ST slope"].unique()
```




    array([1, 2, 3, 0], dtype=int64)




```python
sns.barplot(x="ST slope",y="target", data=dataset)
plt.show()

```


    
![png](output_53_0.png)
    


...

#### Analysing the 'ca' feature


```python

sorted(dataset["max heart rate"].unique())

```




    [60,
     63,
     67,
     69,
     70,
     71,
     72,
     73,
     77,
     78,
     80,
     82,
     83,
     84,
     86,
     87,
     88,
     90,
     91,
     92,
     93,
     94,
     95,
     96,
     97,
     98,
     99,
     100,
     102,
     103,
     104,
     105,
     106,
     107,
     108,
     109,
     110,
     111,
     112,
     113,
     114,
     115,
     116,
     117,
     118,
     119,
     120,
     121,
     122,
     123,
     124,
     125,
     126,
     127,
     128,
     129,
     130,
     131,
     132,
     133,
     134,
     135,
     136,
     137,
     138,
     139,
     140,
     141,
     142,
     143,
     144,
     145,
     146,
     147,
     148,
     149,
     150,
     151,
     152,
     153,
     154,
     155,
     156,
     157,
     158,
     159,
     160,
     161,
     162,
     163,
     164,
     165,
     166,
     167,
     168,
     169,
     170,
     171,
     172,
     173,
     174,
     175,
     176,
     177,
     178,
     179,
     180,
     181,
     182,
     184,
     185,
     186,
     187,
     188,
     190,
     192,
     194,
     195,
     202]




```python
sns.barplot(x="target", y="max heart rate", data=dataset, estimator=np.mean)
plt.title("Average Max Heart Rate by Target")
plt.show()
```


    
![png](output_57_0.png)
    


sentence


```python
# Select the required columns
subData = dataset[['age', 
                   'chest pain type', 
                   'resting bp s', 
                   'fasting blood sugar', 
                   'max heart rate', 
                     
                  ]]

# Create the pairplot
sns.pairplot(subData)
plt.show()
```


    
![png](output_59_0.png)
    


sentence 


```python
sns.catplot(x="target", y="cholesterol", hue="sex", kind="bar", data=dataset)
plt.title('Cholesterol vs Heart Disease', size=25)
plt.xlabel('Heart Disease', size=20)
plt.ylabel('Cholesterol', size=20)
```




    Text(37.34880208333334, 0.5, 'Cholesterol')




    
![png](output_61_1.png)
    



```python
sns.catplot(x="target", y="max heart rate", hue="chest pain type", kind="bar", data=dataset)
plt.title('Max Heart Rate vs Heart Disease', size=25)
plt.xlabel('Heart Disease', size=20)
plt.ylabel('Max Heart Rate', size=20)
```




    Text(45.81971450617284, 0.5, 'Max Heart Rate')




    
![png](output_62_1.png)
    


##### The barplot shows how ST depression (oldpeak) differs between patients with and without heart disease, grouped by slope."


```python
plt.figure(figsize=(12,8))
sns.boxplot(x='target', y='cholesterol', hue='sex', data=dataset)
plt.title("Cholesterol Level vs. Heart Disease", fontsize=20)
plt.xlabel("Heart Disease Target", fontsize=16)
plt.ylabel("Cholesterol Level", fontsize=16)
plt.show()
```


    
![png](output_64_0.png)
    


##### The boxplot shows the distribution of cholesterol levels between patients with and without heart disease, grouped by sex.

## Train Test split


```python
# Split dataset into predictors (X) and target (y)
# Encode categorical variables
X = pd.get_dummies(dataset.drop("target", axis=1), drop_first=True)
y = dataset["target"]

# Train-test split (80% train, 20% test)
X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.20, random_state=0)
```


```python
X_test.shape
```




    (238, 14)




```python
X_test.shape
```




    (238, 14)




```python
Y_train.shape
```




    (952,)




```python
Y_test.shape
```




    (238,)



## Model Fitting

#### Logistic Regression


```python
# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, Y_train)

# Predictions
Y_pred_lr = lr.predict(X_test)
```

####  Evaluate performance



```python
print("Accuracy:", accuracy_score(Y_test, Y_pred_lr))

print("\nConfusion Matrix:\n", confusion_matrix(Y_test, Y_pred_lr))

print("\nClassification Report:\n", classification_report(Y_test, Y_pred_lr))
```

    Accuracy: 0.8235294117647058
    
    Confusion Matrix:
     [[ 86  23]
     [ 19 110]]
    
    Classification Report:
                   precision    recall  f1-score   support
    
               0       0.82      0.79      0.80       109
               1       0.83      0.85      0.84       129
    
        accuracy                           0.82       238
       macro avg       0.82      0.82      0.82       238
    weighted avg       0.82      0.82      0.82       238
    
    

#### Plot Confusion Matrix



```python
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(Y_test, Y_pred_lr), annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
```


    
![png](output_78_0.png)
    



```python


y_prob = lr.predict_proba(X_test)[:,1]  # probabilities for positive class
fpr, tpr, thresholds = roc_curve(Y_test, y_prob)

plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, label="ROC Curve")
plt.plot([0,1], [0,1], 'k--', label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

print("AUC Score:", roc_auc_score(Y_test, y_prob))

```


    
![png](output_79_0.png)
    


    AUC Score: 0.9024251475712964
    


```python
importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": lr.coef_[0]
}).sort_values(by="Coefficient", ascending=False)

print(importance)

```

                                 Feature  Coefficient
    10                          ST slope     1.389638
    1                                sex     1.285421
    5                fasting blood sugar     0.831555
    8                    exercise angina     0.750052
    2                    chest pain type     0.651082
    9                            oldpeak     0.389645
    6                        resting ecg     0.194014
    13    Chest pain type_Typical Angina     0.149294
    0                                age     0.009429
    3                       resting bp s     0.006299
    4                        cholesterol    -0.003402
    7                     max heart rate    -0.011710
    11   Chest pain type_Atypical Angina    -0.209719
    12  Chest pain type_Non-Anginal Pain    -0.825475
    

##### ✅ Check Model Performance
##### Look at accuracy, precision, recall, F1-score.
##### If accuracy is low → your model may need improvement.

#### Decision Tree


```python
# 4. Decision Tree model
dt = DecisionTreeClassifier(random_state=0)
dt.fit(X_train, Y_train)

# 5. Accuracy
print("Decision Tree Accuracy:", accuracy_score(Y_test, dt.predict(X_test))*100)
```

    Decision Tree Accuracy: 88.65546218487394
    

#### Random Forest


```python
rf = RandomForestClassifier(n_estimators=100, random_state=0)
rf.fit(X_train, Y_train)
print("Random Forest Accuracy:", rf.score(X_test, Y_test)*100)
```

    Random Forest Accuracy: 93.27731092436974
    

#### Support Vector Machine (SVM)


```python
svm = SVC(probability=True, random_state=0)
svm.fit(X_train, Y_train)
print("SVM Accuracy:", svm.score(X_test, Y_test)*100)
```

    SVM Accuracy: 69.32773109243698
    

### Use Cross-Validation

###### Cross-validation checks model performance more reliably


```python
scores = cross_val_score(rf, X, y, cv=5)  # 5-fold CV
print("Random Forest CV Accuracy:", scores.mean()*100)
```

    Random Forest CV Accuracy: 93.78151260504201
    


```python

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=0),
    "Random Forest": RandomForestClassifier(random_state=0),
    "SVM": SVC()
}

for name, model in models.items():
    model.fit(X_train, Y_train)
    y_pred = model.predict(X_test)
    print(f"\n{name} Accuracy: {accuracy_score(Y_test, y_pred):.2f}")
    print("Confusion Matrix:\n", confusion_matrix(Y_test, y_pred))
    print("Classification Report:\n", classification_report(Y_test, y_pred))
```

    
    Logistic Regression Accuracy: 0.82
    Confusion Matrix:
     [[ 86  23]
     [ 19 110]]
    Classification Report:
                   precision    recall  f1-score   support
    
               0       0.82      0.79      0.80       109
               1       0.83      0.85      0.84       129
    
        accuracy                           0.82       238
       macro avg       0.82      0.82      0.82       238
    weighted avg       0.82      0.82      0.82       238
    
    
    Decision Tree Accuracy: 0.89
    Confusion Matrix:
     [[ 96  13]
     [ 14 115]]
    Classification Report:
                   precision    recall  f1-score   support
    
               0       0.87      0.88      0.88       109
               1       0.90      0.89      0.89       129
    
        accuracy                           0.89       238
       macro avg       0.89      0.89      0.89       238
    weighted avg       0.89      0.89      0.89       238
    
    
    Random Forest Accuracy: 0.93
    Confusion Matrix:
     [[100   9]
     [  7 122]]
    Classification Report:
                   precision    recall  f1-score   support
    
               0       0.93      0.92      0.93       109
               1       0.93      0.95      0.94       129
    
        accuracy                           0.93       238
       macro avg       0.93      0.93      0.93       238
    weighted avg       0.93      0.93      0.93       238
    
    
    SVM Accuracy: 0.69
    Confusion Matrix:
     [[80 29]
     [44 85]]
    Classification Report:
                   precision    recall  f1-score   support
    
               0       0.65      0.73      0.69       109
               1       0.75      0.66      0.70       129
    
        accuracy                           0.69       238
       macro avg       0.70      0.70      0.69       238
    weighted avg       0.70      0.69      0.69       238
    
    

###### all model accuracies side by side, so you can decide which is best.

#### Save Model and Load Model


```python
import pickle

# 🔹 Save the model
with open(r"C:\Users\M.SUSHANT\Desktop\Growfinix_Project_1_(heart_disease_model)\heart_disease_model.pkl", "wb") as f:
    pickle.dump(lr, f)

print("Model saved successfully ✅")

# 🔹 Load the model
with open(r"C:\Users\M.SUSHANT\Desktop\Growfinix_Project_1_(heart_disease_model)\heart_disease_model.pkl", "rb") as f:
    loaded_model = pickle.load(f)

# 🔹 Test prediction
print("Sample Prediction:", loaded_model.predict(X_test[:5]))

```

    Model saved successfully ✅
    Sample Prediction: [1 1 1 1 1]
    
