from pathlib import Path
import json,numpy as np,pandas as pd,streamlit as st
BASE=Path(__file__).resolve().parent;ART=BASE/'artifacts';csv=next((p for p in [BASE/'Loan+Approval+Prediction.csv',BASE/'Loan_Approval_clean.csv',BASE/'data'/'Loan_Approval_Prediction.csv'] if p.exists()),None)
st.set_page_config(page_title='PrêtClair | Analyse',page_icon='◈',layout='wide')
st.markdown('<style>.stApp{background:#f5f8f6;color:#152d38}.block-container{max-width:1450px}.hero{background:linear-gradient(110deg,#142e3c,#167b72);padding:2rem;border-radius:22px;color:white}.hero h1{color:white}.stMetric{background:white;padding:1rem;border-radius:14px}</style>',unsafe_allow_html=True)
df=pd.read_csv(csv,na_values=['',' ','NA','N/A','None','null','?']).replace(r'^\s*$',np.nan,regex=True) if csv else None
st.sidebar.title('◈ PrêtClair');page=st.sidebar.radio('Navigation',['Accueil / contexte','Exploration','Prétraitement','Modélisation & résultats','Prédiction interactive','À propos'])
if df is None:st.warning('CSV absent : placer Loan+Approval+Prediction.csv à côté de app.py.')
if page=='Accueil / contexte':
 st.markdown('<div class="hero"><h1>Lire les dossiers, éclairer les données.</h1><p>Exploration pédagogique d’un jeu historique .</p></div>',unsafe_allow_html=True)
 if df is not None:
  a,b,c=st.columns(3);a.metric('Dossiers',len(df));b.metric('Variables',len(df.columns));c.metric('Valeurs manquantes',int(df.isna().sum().sum()))
 st.warning('Ce travail rest à but pédagogique; Ne pas utiliser pour accorder ou refuser un prêt; validation externe, examen d’équité et supervision sont indispensables.KEYCE KEYCE CAMEROUN. MASTER2 IA & DATA SCIENCE. Auteur : Kenne TCHINDA.');st.info('Données originales : https://www.kaggle.com/datasets/ninzaami/loan-prediction-dataset ')
elif page=='Exploration':
 st.title('Exploration');
 if df is not None:
  import plotly.express as px
  t1,t2=st.tabs(['Univariée','Bivariée'])
  with t1:
   a,b=st.columns(2);cat=a.selectbox('Catégorie',['Loan_Status','Married','Dependents','Education','Property_Area','Gender']);a.plotly_chart(px.histogram(df,x=cat,color='Loan_Status' if cat!='Loan_Status' else None,barmode='group'),use_container_width=True);num=b.selectbox('Numérique',['ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term','Credit_History']);b.plotly_chart(px.histogram(df,x=num,color='Loan_Status'),use_container_width=True)
  with t2:
   a,b=st.columns(2);num=a.selectbox('Boîte',['ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term','Credit_History']);a.plotly_chart(px.box(df,x='Loan_Status',y=num,color='Loan_Status'),use_container_width=True);cat=b.selectbox('Croisement',['Property_Area','Education','Married','Dependents']);b.dataframe(pd.crosstab(df[cat].fillna('Manquant'),df.Loan_Status,normalize='index').round(3),use_container_width=True)
elif page=='Prétraitement':
 st.title('Prétraitement');st.write('Nettoyage de sentinelles et Dependents 3+, séparation stratifiée préalable; imputation médiane numérique/mode catégoriel fit sur train uniquement et dans chaque pli CV. Loan_ID, Gender et Self_Employed exclus.');
 if df is not None:st.dataframe(df.isna().sum().rename('NaN source').to_frame().query('`NaN source`>0'))
 st.info('Les NaN visibles dans le CSV sont attendus avant imputation; les matrices calculées sont assertées sans NaN.')
elif page=='Modélisation & résultats':
 st.title('Modélisation & résultats');p=ART/'metrics.json'
 if p.exists():
  m=json.loads(p.read_text());q=m['test'];cols=st.columns(5)
  for c,l,k in zip(cols,['Accuracy','Précision','Rappel','F1','ROC-AUC'],['accuracy','precision','recall','f1','auc']):c.metric(l,f'{q[k]:.3f}')
  if (ART/'learning_curves.png').exists():st.image(str(ART/'learning_curves.png'),caption='Courbes train/validation, verticale = époque optimale, log loss CV.')
  import plotly.express as px,plotly.graph_objects as go
  st.plotly_chart(px.imshow(q['confusion_matrix'],x=['N prédit','Y prédit'],y=['N réel','Y réel'],text_auto=True),use_container_width=True);r=go.Figure();r.add_scatter(x=q['roc_curve']['fpr'],y=q['roc_curve']['tpr'],mode='lines',name='ROC');r.add_scatter(x=[0,1],y=[0,1],mode='lines',name='Hasard',line={'dash':'dash'});st.plotly_chart(r,use_container_width=True)
  if (ART/'cv_results.csv').exists():st.dataframe(pd.read_csv(ART/'cv_results.csv'))
 else:st.info('Artefacts absents; exécutez python train.py.')
elif page=='Prédiction interactive':
 st.title('Prédiction interactive');mp=ART/'model.keras';pp=ART/'preprocessor.joblib'
 if mp.exists() and pp.exists():
  from features import make_features
  with st.form('predict'):
   a,b=st.columns(2);v={'Married':a.selectbox('Marié(e)',['No','Yes']),'Dependents':a.selectbox('Personnes à charge',['0','1','2','3']),'Education':a.selectbox('Formation',['Graduate','Not Graduate']),'Property_Area':a.selectbox('Zone',['Urban','Semiurban','Rural']),'ApplicantIncome':b.slider('Revenu',0,100000,5000),'CoapplicantIncome':b.slider('Revenu co-demandeur',0,50000,0),'LoanAmount':b.slider('Montant prêt',1,800,130),'Loan_Amount_Term':b.select_slider('Durée (mois)',[12,36,60,120,180,240,300,360,480],value=360),'Credit_History':b.selectbox('Historique de crédit',[1,0])};go=st.form_submit_button('Estimer')
  seuil=st.slider('Seuil indicatif',0.,1.,.5,.01)
  if go:
   import joblib,tensorflow as tf
   prob=float(tf.keras.models.load_model(mp, compile=False).predict(joblib.load(pp).transform(make_features(pd.DataFrame([v]))),verbose=0)[0,0]);st.metric('Probabilité expérimentale Y',f'{prob:.1%}');st.progress(prob);st.info('Étiquette indicative : '+('Y' if prob>=seuil else 'N'));st.caption('Pas une décision ou recommandation de crédit.')
 else:st.warning('Modèle absent : exécuter train.py pour créer artifacts/.')
else:st.title('À propos');st.write('Données réduites, potentiellement biaisées; à but pédagogique pour les étudiants KEYCE CAMEROUN. MASTER2 IA & DATA SCIENCE. Auteur : Kenne TCHINDA.');st.write('Données originales : https://www.kaggle.com/datasets/ninzaami/loan-prediction-dataset')
