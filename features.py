import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
NUM=['ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term','Credit_History']; CAT=['Married','Dependents','Education','Property_Area']
def make_features(frame):
 x=frame.drop(columns=['Loan_ID','Gender','Self_Employed','Loan_Status'],errors='ignore').replace(r'^\s*$',np.nan,regex=True).replace(['NA','N/A','None','null','?'],np.nan).copy()
 if 'Dependents' in x:x['Dependents']=x['Dependents'].replace({'3+':'3'}).astype(object)
 for c in NUM:
  if c not in x:x[c]=np.nan
  x[c]=pd.to_numeric(x[c],errors='coerce')
 for c in CAT:
  if c not in x:x[c]=np.nan
  x[c]=x[c].astype(object)
 return x[NUM+CAT]
def make_preprocessor():
 return ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('log',FunctionTransformer(np.log1p,feature_names_out='one-to-one')),('scale',StandardScaler())]),NUM),('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)])
