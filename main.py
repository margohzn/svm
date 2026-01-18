"""svm = support vactor machines - supervised machine learning model - finding best possible boundries (min-max) sperating 
data of different classes with maximum margine"""

from sklearn import datasets 
from sklearn.model_selection import train_test_split
import pandas as pd 
from sklearn import svm 
from sklearn.metrics import accuracy_score

#loading the data set
cancer_dict = datasets.load_breast_cancer() 

#converting dictanoriy into data frame
cancer_df = pd.DataFrame(cancer_dict.data, columns = cancer_dict.feature_names)
#print(cancer_df.head())

#adding target value 
cancer_df["is_cancer"] = cancer_dict.target
print(cancer_df.info())

X = cancer_df.drop("is_cancer", axis = 1)
Y = cancer_df["is_cancer"]

x_train, x_test, y_train, y_test = train_test_split(X,Y, test_size = 0.2, random_state = 42)

#training SVM classifier 
classifier = svm.SVC(kernel = "linear")
classifier.fit(x_train, y_train)

#predict 
y_predict = classifier.predict(x_test)
print(accuracy_score(y_test, y_predict))