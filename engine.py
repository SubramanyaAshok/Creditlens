"""Frozen model inference and feature engineering. No model retraining."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit

PATH = Path(__file__).resolve().parent / 'model'
CONFIG = json.loads((PATH / 'framework.json').read_text())
FEATURES = CONFIG['feature_columns']
CATEGORIES = CONFIG['categorical_features']
INTERNAL_IDS = ['branch_id','supplier_id','manufacturer_id','Current_pincode_ID','State_ID','Employee_code_ID']
ENGINEERED = ['PRI_ACTIVE_RATIO','PRI_OVERDUE_RATIO','has_secondary_account','has_secondary_overdue','credit_score_unavailable']
LABELS = {
 'ltv':'Loan-to-value ratio','disbursed_amount':'Disbursed loan amount','asset_cost':'Asset cost',
 'branch_id':'Branch ID','supplier_id':'Dealer ID','manufacturer_id':'Manufacturer ID',
 'Current_pincode_ID':'Location code','State_ID':'State code','Employee_code_ID':'Originator ID',
 'Employment.Type':'Employment type','PERFORM_CNS.SCORE':'Bureau credit score',
 'PERFORM_CNS.SCORE.DESCRIPTION':'Bureau risk category','Borrower_Age':'Borrower age',
 'AVERAGE_ACCT_AGE_MONTHS':'Average account age (months)','CREDIT_HISTORY_MONTHS':'Credit history (months)',
 'PRIMARY.INSTAL.AMT':'Primary installment','SEC.INSTAL.AMT':'Secondary installment',
 'NEW.ACCTS.IN.LAST.SIX.MONTHS':'Recent new accounts','DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS':'Recent delinquent accounts',
 'NO.OF_INQUIRIES':'Credit inquiries','PRI_ACTIVE_RATIO':'Primary active-account ratio',
 'PRI_OVERDUE_RATIO':'Primary overdue ratio','has_secondary_account':'Has secondary accounts',
 'has_secondary_overdue':'Has secondary overdue accounts','credit_score_unavailable':'Credit score unavailable',
 'Aadhar_flag':'Aadhaar shared','PAN_flag':'PAN shared','VoterID_flag':'Voter ID shared','Driving_flag':'Driving licence shared','Passport_flag':'Passport shared'
}
for prefix, group in [('PRI','Primary'),('SEC','Secondary')]:
    for key, name in [('NO.OF.ACCTS','accounts'),('ACTIVE.ACCTS','active accounts'),('OVERDUE.ACCTS','overdue accounts'),('CURRENT.BALANCE','outstanding balance'),('SANCTIONED.AMOUNT','sanctioned credit'),('DISBURSED.AMOUNT','historical disbursed credit')]:
        LABELS[prefix+'.'+key] = group+' '+name

# Synthetic example, not a historical customer. Codes are examples from the project,
# not a mapping from public postcodes or dealer names. All fields editable.
DEMO = {
 'disbursed_amount':60000.0,'asset_cost':75000.0,'ltv':80.0,
 'branch_id':'138','supplier_id':'Unknown','manufacturer_id':'45',
 'Current_pincode_ID':'3396','Employment.Type':'Salaried','State_ID':'14','Employee_code_ID':'2293',
 'Aadhar_flag':1,'PAN_flag':1,'VoterID_flag':0,'Driving_flag':0,'Passport_flag':0,
 'PERFORM_CNS.SCORE':738,'PERFORM_CNS.SCORE.DESCRIPTION':'C-Very Low Risk',
 'PRI.NO.OF.ACCTS':3,'PRI.ACTIVE.ACCTS':1,'PRI.OVERDUE.ACCTS':0,
 'PRI.CURRENT.BALANCE':20000.0,'PRI.SANCTIONED.AMOUNT':50000.0,'PRI.DISBURSED.AMOUNT':45000.0,
 'SEC.NO.OF.ACCTS':0,'SEC.ACTIVE.ACCTS':0,'SEC.OVERDUE.ACCTS':0,
 'SEC.CURRENT.BALANCE':0.0,'SEC.SANCTIONED.AMOUNT':0.0,'SEC.DISBURSED.AMOUNT':0.0,
 'PRIMARY.INSTAL.AMT':3200.0,'SEC.INSTAL.AMT':0.0,
 'NEW.ACCTS.IN.LAST.SIX.MONTHS':1,'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS':0,'NO.OF_INQUIRIES':1,
 'Borrower_Age':29.0,'AVERAGE_ACCT_AGE_MONTHS':24,'CREDIT_HISTORY_MONTHS':48
}

def load_model():
    cb=CatBoostClassifier()
    cb.load_model(str(PATH / 'catboost.cbm'))
    if cb.feature_names_ != FEATURES or [FEATURES[i] for i in cb.get_cat_feature_indices()] != [f for f in FEATURES if f in CATEGORIES]:
        raise ValueError('Model feature schema does not match framework metadata.')
    return cb

def prepare_profile(profile):
    d=dict(profile)
    missing = [f for f in FEATURES if f not in ENGINEERED and f not in d]
    if missing: raise ValueError('Missing fields: '+', '.join(missing))
    for f in FEATURES:
        if f in ENGINEERED: continue
        if f in CATEGORIES:
            val=str(d[f]).strip()
            d[f]=val if val else 'Unknown'
        else:
            d[f]=float(d[f])
            if not np.isfinite(d[f]) or d[f]<0: raise ValueError(LABELS.get(f,f)+' must be finite and nonnegative.')
    if d['disbursed_amount']<=0 or d['asset_cost']<=0:
        raise ValueError('Asset cost and disbursed amount must both be positive.')
    if not 18<=d['Borrower_Age']<=100:
        raise ValueError('Enter borrower age between 18 and 100 years.')
    if d['ltv']>200:
        raise ValueError('Enter LTV as a percentage (0–200), based on the lender’s reported LTV.')
    for prefix in ['PRI','SEC']:
        total=d[prefix+'.NO.OF.ACCTS']
        for key in ['ACTIVE.ACCTS','OVERDUE.ACCTS']:
            if d[prefix+'.'+key]>total:
                raise ValueError(f'{LABELS[prefix+"."+key]} cannot exceed total accounts.')
    if d['AVERAGE_ACCT_AGE_MONTHS']>d['CREDIT_HISTORY_MONTHS']:
        raise ValueError('Average account age cannot exceed length of credit history.')
    n=d['PRI.NO.OF.ACCTS']
    d['PRI_ACTIVE_RATIO']=d['PRI.ACTIVE.ACCTS']/n if n else 0.0
    d['PRI_OVERDUE_RATIO']=d['PRI.OVERDUE.ACCTS']/n if n else 0.0
    d['has_secondary_account']=int(d['SEC.NO.OF.ACCTS']>0)
    d['has_secondary_overdue']=int(d['SEC.OVERDUE.ACCTS']>0)
    d['credit_score_unavailable']=int(d['PERFORM_CNS.SCORE']==0)
    return pd.DataFrame([{f:d[f] for f in FEATURES}],columns=FEATURES)

def risk_category(prob):
    # Matches original pd.cut(..., right=True, include_lowest=True).
    i=int(np.searchsorted(CONFIG['risk_bin_edges'][1:],prob,side='left'))
    return CONFIG['risk_labels'][min(i,len(CONFIG['risk_labels'])-1)]

def analyze(model, profile):
    X=prepare_profile(profile)
    raw=float(model.predict_proba(X)[0,1])
    a=CONFIG['calibration_coefficient']; b=CONFIG['calibration_intercept']
    z=a*logit(np.clip(raw,1e-6,1-1e-6))+b
    pdcal=float(expit(z))
    shap_row=model.get_feature_importance(Pool(X,cat_features=CATEGORIES),type='ShapValues')[0]
    contributions=a*shap_row[:-1]
    base=a*shap_row[-1]+b
    reconstructed=float(expit(base+contributions.sum()))
    exact=bool(abs(pdcal-reconstructed)<1e-8)
    # Raw-probability clipping was part of the original pipeline. In the rare
    # event clipping breaks additivity, retain the correct PD and label SHAP approximate.
    factors=pd.DataFrame({'Feature':FEATURES,'Label':[LABELS.get(f,f) for f in FEATURES],
                          'Value':[X.iloc[0][f] for f in FEATURES],
                          'Contribution':contributions})
    return dict(raw=raw,pd=pdcal,category=risk_category(pdcal),factors=factors,base=float(base),
                calibrated_score=float(z),reconstruction_error=abs(pdcal-reconstructed),
                exact=exact,inputs=X,unknown=[f for f in CATEGORIES if X.iloc[0][f]=='Unknown'])

def financial_scenario(pdcal,exposure,lgd,margin):
    expected_loss=pdcal*exposure*lgd
    expected_profit=exposure*((1-pdcal)*margin-pdcal*lgd)
    threshold=margin/(lgd+margin) if lgd+margin else None
    return dict(expected_loss=expected_loss,expected_profit=expected_profit,threshold=threshold,
                loss_rate=expected_loss/exposure if exposure else 0.0)
