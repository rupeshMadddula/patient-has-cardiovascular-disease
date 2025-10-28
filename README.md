________________________________________
Predicting Cardio Vascular Disease using (Logistic Regression) Model Inference Document 
Model Information
                 Model Type: Logistic Regression(Binary Classification)
1.Library Used:
from warnings import filterwarnings #to ignore warnings
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns
from sklearn.model_selection import train_test_split
import statsmodels
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler 
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve
from sklearn.metrics import accuracy_score
2. Data Preparation
2.1 Read the Data: Read first five observations
 
Total Number of variables and observations
	Number of observations (rows): 4240
	Number of variables (columns): 16
 2.2 Check the Data Type
Interpretation: The variables 
'age','cigsPerDay','totChol','sysBP','diaBP','BMI','heartRate','glucose' are numerical.

From the above output, we see that the data type of original data of 'male', 'BPMeds', 'prevalentStroke','prevalentHyp','diabetes' , ‘CVD’ is of  'int64' or 'float64'.

But according to the data definition, 'male', 'BPMeds', 'prevalentStroke','prevalentHyp','diabetes', ‘CVD’ is a categorical variable, which is wrongly interpreted as 'int64'or 'float64', so we will convert these variables data type to 'object' for the original data.

                           
Data before Conversion	Data After Conversion
#   Column           Non-Null Count  Dtype           
---  ------           --------------  -----  
 0   male             4240 non-null   int64  
 1   age              4240 non-null   int64  
 2   education        4135 non-null   float64
 3   currentSmoker    4240 non-null   int64  
 4   cigsPerDay       4211 non-null   float64
 5   BPMeds           4187 non-null   float64
 6   prevalentStroke  4240 non-null   int64  
 7   prevalentHyp     4240 non-null   int64  
 8   diabetes         4240 non-null   int64  
 9   totChol          4190 non-null   float64
 10  sysBP            4240 non-null   float64
 11  diaBP            4240 non-null   float64
 12  BMI              4221 non-null   float64
 13  heartRate        4239 non-null   float64
 14  glucose          3852 non-null   float64
 15  CVD              4240 non-null   int64
	#   Column           Non-Null Count  Dtype  
---  ------           --------------  -----  
 0   male             4240 non-null   object 
 1   age              4240 non-null   int64  
 2   education        4135 non-null   float64
 3   currentSmoker    4240 non-null   int64  
 4   cigsPerDay       4211 non-null   float64
 5   BPMeds           4187 non-null   object 
 6   prevalentStroke  4240 non-null   object 
 7   prevalentHyp     4240 non-null   object 
 8   diabetes         4240 non-null   object 
 9   totChol          4190 non-null   float64
 10  sysBP            4240 non-null   float64
 11  diaBP            4240 non-null   float64
 12  BMI              4221 non-null   float64
 13  heartRate        4239 non-null   float64
 14  glucose          3852 non-null   float64
 15  CVD              4240 non-null   object


Now,all the data have correct datatypes

2.3 Remove Insignificant Variables, if its applicable.


•	We have droped CurrentSmoker because CurrentSmoker can be identified using cigsPerDay ,if a cidsPerDay more than 0 he seems to be smoker else not a smoker,it gives no new information.Also there are zero non smoker cuurently have  cigsPerDay more than one
•	We have also droped education ,as education doesnt do anything with Cardio Vascular Disease







Data after removing insignificant variables

  

2.4 Distribution of Variables
 Distribution of numeric independent variables  
Skewness:
age          0.228867
cigsPerDay   1.247052
totChol      0.871881
sysBP        1.145285
diaBP        0.713250
BMI          0.982183
heartRate    0.644372
glucose      6.214948
dtype: float64

 
There are some outliers but Logistic regression models are not much impacted due to the presence of outliers because the sigmoid function tapers the outliers. However, extreme outliers may affect the performance of the model and lower its performance ,there are no such cases so leaving the outliers as it is.

Distribution of categoric independent variable

 
 





Distribution of dependent variable

 
We observe a imbalance in the target variable where class 0(No CVD) have 3596 records and class 1(Have CVD) 688 records. It may affect the model performance.

2.5 Missing Value Treatment

 
Glucose have higher percentage of missing values of  9 .15%
•	In cigsPerDay ,all the missing records seems to be a smoker,so mean of smoker is taken to fill missing values.
•	For Glucose ,we observe out of 388 missing record ,384 dont have diabetes, so we have consider median of glucose who have diabetes and dont have diabetes seperatetly to fill the values because both the median differs largely where 78 for diabetes pstient and 145 for non diabetes patient.
•	For BPMeds ,we observe out of 53 missing records,42 dont have CVD so we have consider mode value of who have CVD and who don’t have CVD seperatetly and filled the values.Both modes value were 0.
•	For other variables such as totChol,BMI and heartrate ,we took mean of all variables and filed the missing values.
2.6 Dummy Encode the Categorical Variables

 Split the dependent and independent variables.
•	Features Used(Independent): (All variables except ‘education’ ,‘Current smoker’ and ‘CVD’)
•	Target Variable(Dependent): (CVD)

 Filter numerical and categorical variables.

•	Numerical Variables: (age, cigsPerDay, totChol, sysBP, diaBP, BMI, heartRate,'glucose)
•	Categorical Variable: (male,BPMeds,prevalentStroke, prevalentHyp, diabetes)

The logistic regression method fails in presence of categorical variables. To overcome this we use (n-1) dummy encoding. 

So,we have Encode the each categorical variable and create (n-1) dummy variables for n categories of the variable.

Result:

<class 'pandas.core.frame.DataFrame'>
RangeIndex: 4240 entries, 0 to 4239
Data columns (total 5 columns):
 #   Column             Non-Null Count  Dtype
---  ------             --------------  -----
 0   male_1             4240 non-null   uint8
 1   BPMeds_1.0         4240 non-null   uint8
 2   prevalentStroke_1  4240 non-null   uint8
 3   prevalentHyp_1     4240 non-null   uint8
 4   diabetes_1         4240 non-null   uint8
dtypes: uint8(5)
memory usage: 20.8 KB (Now ,all data is in 8 bit unsigned Integer,numerical format)

2.7 Scale the Data 

We scale the variables to get all the variables in the same range. With this, we can avoid a problem in which some features come to dominate solely because they tend to have larger values than others.

We have used StandardScalar from sklearn.preprocessing  for standardization
Standard scaler transforms the numerical data ,so that it has mean of 0 and a standard deviation of 1

Concatenate scaled numerical and dummy encoded categorical variables

We have concatenate the dummy variables with numeric features to create a dataframe of all independent variables
Sample Result of first five observation after standardization and concatenate:
 
2.8 Train-Test Split
We have split 80 % data for training the model and 20% data for testing the model
Shape of data after split
X_train (3392, 14)
y_train (3392,)
X_test (848, 14)
y_test (848,)
Note:while using the 'Logit' method in the Statsmodels library, the method do not consider the intercept by default,we can add the intercept to the set of independent variables using 'add_constant()'


3. Logistic Regression (Full Model)

Build a full logistic model on a training dataset

We build a logistic regression model using statsmodel library

logreg = sm.Logit(y_train, X_train).fit()


Here is summary of model





Optimization terminated successfully.
         Current function value: 0.381633
         Iterations 7
                           Logit Regression Results                           
==============================================================================
Dep. Variable:                    CVD   No. Observations:                 3392
Model:                          Logit   Df Residuals:                     3378
Method:                           MLE   Df Model:                           13
Date:                Sun, 01 Oct 2023   Pseudo R-squ.:                  0.1049
Time:                        15:43:05   Log-Likelihood:                -1294.5
converged:                       True   LL-Null:                       -1446.3
Covariance Type:            nonrobust   LLR p-value:                 4.409e-57
=====================================================================================
                        coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------
const                -2.2482      0.094    -23.927      0.000      -2.432      -2.064
age                   0.5363      0.059      9.166      0.000       0.422       0.651
cigsPerDay            0.2126      0.052      4.085      0.000       0.111       0.315
totChol               0.0683      0.053      1.301      0.193      -0.035       0.171
sysBP                 0.2227      0.087      2.564      0.010       0.052       0.393
diaBP                 0.0237      0.080      0.295      0.768      -0.134       0.181
BMI                   0.0624      0.052      1.206      0.228      -0.039       0.164
heartRate            -0.0039      0.052     -0.074      0.941      -0.106       0.098
glucose               0.1739      0.055      3.171      0.002       0.066       0.281
male_1                0.4518      0.112      4.038      0.000       0.232       0.671
BPMeds_1              0.2252      0.244      0.921      0.357      -0.254       0.704
prevalentStroke_1     0.7769      0.508      1.529      0.126      -0.219       1.773
prevalentHyp_1        0.2449      0.141      1.736      0.083      -0.032       0.521
diabetes_1            0.0912      0.327      0.279      0.780      -0.550       0.732

Interpretation: The `Pseudo R-squ.` obtained from the above model summary is the value of `McFadden's R-squared`. 
Where,
Log-Likelihood: It is the maximum value of the log-likelihood function
LL-Null: It is the maximum value of the log-likelihood function for the model containing only the intercept 

The LLR p-value is less than 0.05, implies that the model is significant

Calculate the AIC (Akaike Information Criterion) value

AIC: 2616.996489332376 (We can use the AIC value to compare different models created on the same dataset)






Interpret the odds for each variable 
 
Age: An odds  of 1.70  suggests that for each additional year of age, the odds of having Cardiovascular disease increase by about 1.70 times, assuming all other variables are held constant.
CigsPerDay: An odds  of 1.23 suggests that for each additional cigarette smoked per day, the odds of having Cardiovascular disease increase by about 1.23 times, assuming all other variables are held constant.
totChol: An odds  of 1.07 suggests that for each additional unit increase in total cholesterol level, the odds of having Cardiovascular disease increase by about 1.07 times, assuming all other variables are held constant.
SysBP: An odds  of 1.24 suggests that for each additional unit increase in systolic blood pressure, the odds of having Cardiovascular disease increase by about 1.24 times, assuming all other variables are held constant.
DiaBP: An odds  of 1.02 suggests that for each additional unit increase in diastolic blood pressure, the odds of having Cardiovascular disease increase by about 1.02 times, assuming all other variables are held constant.
BMI: An odds  of 1.06 suggests that for each additional unit increase in body mass index (BMI), the odds of having Cardiovascular disease increase by about 1.06 times, assuming all other variables are held constant.
HeartRate:An odds of 0.996141 for heart rate means that for each additional unit increase in heart rate, the odds of having cardiovascular disease are multiplied by 0.996141, assuming all other variables in the model are held constant.Since the odds ratio is less than 1, this suggests that higher heart rates are associated with slightly lower odds of cardiovascular disease according to this model. However, the effect is very small (since 0.996141 is very close to 1), so it might not be practically significant.
Glucose: An odds of 1.18 suggests that for each additional unit increase in glucose level, the odds of having Cardiovascular disease increase by about 1.18 times, assuming all other variables are held constant.
Male: An odds  of 1.57 suggests that being male is associated with 1.57 times higher odds of having Cardiovascular disease, compared to being female, assuming all other variables are held constant.
BPMeds: An odds  of 1.25 suggests that use of blood pressure medication is associated with 1.25 times higher odds of having Cardiovascular disease, compared to not using such medication, assuming all other variables are held constant.
PrevalentStroke: An odds of 2.17 suggests that having a prevalent stroke is associated with 2.17 times higher odds of having Cardiovascular disease, compared to not having a prevalent stroke, assuming all other variables are held constant.
PrevalentHyp: An odds  of 1.27 suggests that having prevalent hypertension is associated with 1.27 times higher odds of having Cardiovascular disease, compared to not having prevalent hypertension, assuming all other variables are held constant.
Diabetes: An odds  of 1.09 suggests that having diabetes is associated with 1.09 times higher odds of having Cardiovascular disease, compared to not having diabetes, assuming all other variables are held constant.

Do predictions on the test set

We got predicted probabilities using

y_pred_prob = logreg.predict(X_test)

Since the target variable can take only two values either 0 or 1. 
We decide the cut-off of 0.5. i.e. if 'y_pred_prob' is less than 0.5, then consider it to be 0 else consider it to be 1.

Plot the confusion matrix

 
True Positive: 8
True Negative: 718
False Positive(Type I error ): 2
False Negative (Type II error):120


Compute various performance metrics

Precision: It is defined as the ratio of true positives to the total positive predictions.
We got 0.8 Precision

Recall: It is the ratio of true positives to the total actual positive observations. It is also known as, `Sensitivity` or `True Positive Rate`.
We got 0.06 Recall

Specificity: It is the ratio of true negatives to the total actual negative observations.
We got Specificity 0.99

f1-score: It is defined as the harmonic mean of precision and recall.
W got F1 score 0.11

Accuracy: It is the ratio of correct predictions (i.e. TN+TP) to the total observations. According to the confusion matrix, it is the ratio of the sum of diagonal elements to the sum of all the in the matrix. It is not a very good measure if the dataset is imbalanced.
We got 85% Accuracy Score

We can also calculate the above measures using the `classification_report()`from sklearn


Here is output of classification_report:

Accuracy: 0.8561320754716981

Classification Report:
               precision    recall  f1-score   support

           0       0.86      1.00      0.92       720
           1       0.80      0.06      0.12       128

    accuracy                           0.86       848
   macro avg       0.83      0.53      0.52       848
weighted avg       0.85      0.86      0.80       848



Interpretation: Inference regarding the accuracy of the logistic regression model.

The model has an overall accuracy of 85%, which means it correctly predicted the class for 85% of samples in your test set.

For class 0:
1.The model has a high precision of 0.86, meaning that when it predicts a sample is in class 0(NO CVD), it is correct 86% of the time.
2.The recall is extremely high at 1.00, indicating that the model correctly identified mostly 100% of all actual class 0(NO CVD) samples.
3.The F1-score, which balances precision and recall, is 92%. This suggests that the model performs very well on class 0(NO CVD).

For class 1:
1.The precision is 0.80, so when the model predicts a sample is in class 1(CVD), it is correct 70% of the time.
2.However, the recall is quite low at 0.06, meaning the model only correctly identified 6% of all actual class 1(CVD) samples.
3.The F1-score is 12%, indicating that the model’s performance on class 1(CVD) is not as good as its performance on class 0(NO CVD).

Type II Error (False Negative) is high: 

This means a sick person is incorrectly identified as being healthy. The consequence can be more severe as the disease may progress undetected, leading to delayed treatment and potentially poorer outcomes.
This may be due to imbalance in the data of class 1 and class 0,need to find solution to improve this by handling imbalanced data or anyother aproach

Kappa score:

Kappa score:  0.09616997483925072

Interpretation:The inference based on the kappa score value and this model falls under which agreeemnet.

The Kappa score (or Cohen’s Kappa coefficient) is a statistic that measures inter-annotator agreement. It takes into account the agreement occurring by chance. The Kappa score ranges from -1 to 1:

 

In our case, a Kappa score of 0.096 is close to 0.10, which indicates that there is slight agreement. This suggests that the model’s predictions are not in good agreement with the actual values. We might want to consider improving our model or using a different model to increase this score.






Plot the ROC curve

 
Interpretation:Inference based on the obtained ROC curve and AUC score

•	The red dotted line represents the ROC curve of a purely random classifier; a good classifier stays as far away from that line as possible (toward the top-left corner)
•	From the above plot, we can see that our classifier (logistic regression) is away from the dotted line
•	An AUC of 0.75 means that, given a random positive instance and a random negative instance, there’s a 75% chance that your model will rank the positive instance higher than the negative one. This suggests that your model has a reasonably good discriminative ability between positive and negative classes. 
•	But it’s important to note that the interpretation of AUC can depend on the specific context and the balance of classes in your dataset. we dont have balance of classes

3.1 Identify the Best Cut-off Value
 
3.1.1 Youden's Index

Youden’s Index can be used to find the optimal threshold in logistic regression. The process involves calculating the sensitivity and specificity for various threshold values, then selecting the threshold that maximizes Youden’s Index.

Optimal threshold : 0.15


The confusion matrix, with the optimal threshold computed using Youden's index method
 

Accuracy: 0.8561320754716981

Classification Report:
               precision    recall  f1-score   support

           0       0.94      0.69      0.79       720
           1       0.30      0.73      0.42       128

    accuracy                           0.70       848
   macro avg       0.62      0.71      0.61       848
weighted avg       0.84      0.70      0.74       848

The accuracy of your model is approximately 0.856, which means that about 85.6% of the total predictions were correct.
Looking at the classification report after setting optimal threshold:

For class 0:
•	Precision is 0.94, which means that when the model predicts class 0, it’s correct about 94% of the time.
•	Recall is 0.69, which means the model correctly identifies 69% of all actual instances of class 0.
•	The F1-score, which balances precision and recall, is 0.79.
For class 1:
•	Precision is 0.30, which means that when the model predicts class 1, it’s correct about 30% of the time.
•	Recall is 0.73, which means the model correctly identifies 73% of all actual instances of class 1.
•	The F1-score for class 1 is lower at 0.42.

From these results, it seems like our model does well at predicting class 0(No CVD) but struggles with class 1(CVD), as indicated by the low precision and F1-score for class 1. 
This could be due to an imbalance in the classes in your dataset or other factors. 
Further,We might want to consider techniques for handling imbalanced data or tuning your model further to improve its performance on class 1(CVD) .


