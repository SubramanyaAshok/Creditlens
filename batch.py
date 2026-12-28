"""Structured borrower file ingestion and batch inference; no retraining or data retention."""
from __future__ import annotations
from io import BytesIO
import re
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from engine import CONFIG, FEATURES, CATEGORIES, INTERNAL_IDS, ENGINEERED, LABELS, DEMO, prepare_profile, risk_category

MAX_ROWS = 5000
MAX_BYTES = 20*1024*1024
INPUT_COLUMNS = [c for c in FEATURES if c not in ENGINEERED]
NUMERIC_COLUMNS = [c for c in INPUT_COLUMNS if c not in CATEGORIES]
FLAGS = {'Aadhar_flag','PAN_flag','VoterID_flag','Driving_flag','Passport_flag'}
COUNTS = {
    'PRI.NO.OF.ACCTS','PRI.ACTIVE.ACCTS','PRI.OVERDUE.ACCTS',
    'SEC.NO.OF.ACCTS','SEC.ACTIVE.ACCTS','SEC.OVERDUE.ACCTS',
    'NEW.ACCTS.IN.LAST.SIX.MONTHS','DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS','NO.OF_INQUIRIES',
    'AVERAGE_ACCT_AGE_MONTHS','CREDIT_HISTORY_MONTHS','PERFORM_CNS.SCORE'
}
RAW_ALTERNATIVES = {
    'Borrower_Age': ('Date.of.Birth','DisbursalDate'),
    'AVERAGE_ACCT_AGE_MONTHS': ('AVERAGE.ACCT.AGE',),
    'CREDIT_HISTORY_MONTHS': ('CREDIT.HISTORY.LENGTH',),
}

def template_frame():
    """Two explicitly fictional sample scenarios, with model input columns in exact order."""
    row1=dict(DEMO)
    row2={**DEMO,'disbursed_amount':48000.0,'asset_cost':80000.0,'ltv':60.0,
          'Borrower_Age':36,'PERFORM_CNS.SCORE':825,'PERFORM_CNS.SCORE.DESCRIPTION':'A-Very Low Risk',
          'NO.OF_INQUIRIES':0}
    return pd.DataFrame([row1,row2],columns=INPUT_COLUMNS)

def template_csv():
    return template_frame().to_csv(index=False).encode('utf-8-sig')

def field_guide():
    rows = []
    for col in INPUT_COLUMNS:
        if col in CATEGORIES:
            detail = 'Exact historical category string. Leave blank only if unavailable (Unknown).'
            if col in INTERNAL_IDS:
                detail = 'Anonymized lender-specific code, not a publicly known ID or postal code; blank becomes Unknown.'
        elif col in FLAGS:
            detail = '0 = not shared, 1 = shared; never provide document numbers.'
        elif col == 'ltv':
            detail = 'Lender-reported LTV in percentage points, e.g. 80 for 80%.'
        elif col == 'Borrower_Age':
            detail = 'Age at loan disbursal in years; or provide Date.of.Birth and DisbursalDate.'
        elif col in RAW_ALTERNATIVES:
            detail = 'Number of months; original-format values like 2yrs 5mon are also accepted in the original column.'
        elif col == 'PERFORM_CNS.SCORE':
            detail = 'Bureau score; 0 means genuinely unavailable, not a missing numeric field.'
        elif col in COUNTS:
            detail = 'Nonnegative integer count. Use 0 only for true absence.'
        else:
            detail = 'Nonnegative amount in INR; loan amount and asset cost must be positive.'
        rows.append({'Column':col,'Meaning':LABELS.get(col,col),'Input guidance':detail,
                     'Required': 'Optional category' if col in CATEGORIES else 'Required numeric / original-format alternative'})
    return pd.DataFrame(rows)

def workbook_sheets(data, filename):
    if len(data)>MAX_BYTES:
        raise ValueError(f'File exceeds the {MAX_BYTES//1024//1024} MB upload limit.')
    lower=filename.lower()
    if lower.endswith('.xlsx'):
        with pd.ExcelFile(BytesIO(data), engine='openpyxl') as book:
            return book.sheet_names
    if lower.endswith('.csv'):
        return ['CSV']
    raise ValueError('Upload a .xlsx or .csv file. Save older .xls files as .xlsx first.')

def read_borrower_file(data, filename, sheet_name=None):
    if len(data)>MAX_BYTES:
        raise ValueError(f'File exceeds the {MAX_BYTES//1024//1024} MB upload limit.')
    lower=filename.lower()
    if lower.endswith('.xlsx'):
        df=pd.read_excel(BytesIO(data),sheet_name=sheet_name if sheet_name is not None else 0,
                         engine='openpyxl',nrows=MAX_ROWS+1,dtype=object)
    elif lower.endswith('.csv'):
        df=pd.read_csv(BytesIO(data),dtype=object,nrows=MAX_ROWS+1,encoding='utf-8-sig',skip_blank_lines=False)
    else:
        raise ValueError('Upload a .xlsx or .csv file. Save older .xls files as .xlsx first.')
    if len(df)>MAX_ROWS:
        raise ValueError(f'File exceeds {MAX_ROWS:,} borrower rows. Split it into smaller files.')
    df.columns=[str(c).strip().lstrip('\ufeff') for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError('Duplicate column names found. Give each required field exactly one column.')
    df=df.dropna(how='all')
    if df.empty: raise ValueError('No borrower records found. The first row should contain column headers.')
    return df

def is_blank(v):
    return pd.isna(v) or (isinstance(v,str) and not v.strip())

def missing_required_columns(df):
    cols=set(df.columns)
    missing=[]
    for c in NUMERIC_COLUMNS:
        if c in cols: continue
        if c in RAW_ALTERNATIVES and all(k in cols for k in RAW_ALTERNATIVES[c]): continue
        missing.append(c)
    return missing

def category_string(f,value):
    if is_blank(value): return 'Unknown'
    if f in INTERNAL_IDS:
        # Original identifiers were strings of integer codes. Excel often reads
        # integer identifiers with nulls as floats.
        if isinstance(value,(int,float,np.integer,np.floating)) and not isinstance(value,bool):
            num=float(value)
            return str(int(num)) if np.isfinite(num) and num.is_integer() else str(value).strip()
        s=str(value).strip()
        if re.fullmatch(r'[+-]?\d+\.0+',s):
            return s.split('.')[0]
        return s
    return str(value).strip()

def parse_date(value):
    if is_blank(value): raise ValueError('Missing date.')
    if isinstance(value,(pd.Timestamp,np.datetime64)) or hasattr(value,'year'):
        return pd.Timestamp(value)
    if not isinstance(value,str): raise ValueError('Use an Excel date or DD-MM-YYYY date.')
    s=value.strip()
    for fmt in ['%d-%m-%y','%d-%m-%Y','%d/%m/%Y','%d/%m/%y','%Y-%m-%d']:
        try: return pd.to_datetime(s,format=fmt)
        except (ValueError,TypeError): pass
    raise ValueError('Invalid date; use DD-MM-YYYY or ISO YYYY-MM-DD.')

def parse_months(value):
    if is_blank(value): raise ValueError('Missing credit history duration.')
    s=str(value).strip()
    match=re.fullmatch(r'(\d+)\s*yrs?\s*(\d+)\s*mons?',s,flags=re.I)
    if not match:
        raise ValueError('Use original duration format, e.g. 2yrs 5mon, or enter numeric months in the engineered column.')
    return 12*int(match.group(1))+int(match.group(2))

def age_from_row(row):
    dob=parse_date(row.get('Date.of.Birth'))
    disb=parse_date(row.get('DisbursalDate'))
    # Replicate notebook correction for two-digit years interpreted as future.
    if dob>disb and isinstance(row.get('Date.of.Birth'),str) and re.fullmatch(r'\d{1,2}[-/]\d{1,2}[-/]\d{2}',row['Date.of.Birth'].strip()):
        dob-=pd.DateOffset(years=100)
    if dob>disb: raise ValueError('Date of birth is after the disbursal date.')
    return (disb-dob).days/365.25

def convert_row(row):
    d={}
    for c in INPUT_COLUMNS:
        v=row.get(c)
        if c in CATEGORIES:
            d[c]=category_string(c,v)
            continue
        try:
            if is_blank(v) and c in RAW_ALTERNATIVES:
                if c=='Borrower_Age': v=age_from_row(row)
                else: v=parse_months(row.get(RAW_ALTERNATIVES[c][0]))
            if is_blank(v): raise ValueError('missing numeric input')
            x=float(v)
            if not np.isfinite(x): raise ValueError('input must be finite')
            if x<0: raise ValueError('input must be nonnegative')
            if c in FLAGS and x not in [0,1]: raise ValueError('flag must be 0 or 1')
            if c in COUNTS and not x.is_integer(): raise ValueError('enter a whole number')
            if c=='PERFORM_CNS.SCORE' and x>900: raise ValueError('expected a bureau score of 0–900')
            d[c]=x
        except (ValueError,TypeError,OverflowError) as exc:
            raise ValueError(f'{c}: {exc}') from None
    return d

def score_borrower_file(model, df):
    missing=missing_required_columns(df)
    if missing:
        raise ValueError('Missing model-required numeric columns: '+', '.join(missing)+'. Download the template or provide the original L&T format.')
    valid=[]; errors=[]; row_ids=[]
    for i,row in df.iterrows():
        row_num=int(i)+2
        try:
            prepared=prepare_profile(convert_row(row.to_dict()))
            valid.append(prepared)
            row_ids.append(row_num)
        except (ValueError,TypeError,OverflowError) as exc:
            errors.append({'File row':row_num,'Reason':str(exc)})
    errors=pd.DataFrame(errors,columns=['File row','Reason'])
    x=pd.concat(valid,ignore_index=True) if valid else pd.DataFrame(columns=FEATURES)
    x.index=pd.Index(row_ids,name='File row')
    results=pd.DataFrame(columns=['File row','Raw score','PD','Risk band','Exposure proxy (INR)','Unknown categories'])
    if not valid:
        return {'inputs':x,'results':results,'errors':errors,'total_rows':len(df)}
    raw=np.asarray(model.predict_proba(x))[:,1]
    pdcal=expit(CONFIG['calibration_coefficient']*logit(np.clip(raw,1e-6,1-1e-6))+CONFIG['calibration_intercept'])
    results=pd.DataFrame({
        'File row':row_ids,'Raw score':raw,'PD':pdcal,
        'Risk band':[risk_category(p) for p in pdcal],
        'Exposure proxy (INR)':x['disbursed_amount'].to_numpy(dtype=float),
        'Unknown categories':(x[CATEGORIES]=='Unknown').sum(axis=1).to_numpy(dtype=int),
    })
    return {'inputs':x,'results':results,'errors':errors,'total_rows':len(df)}

def scenario_results(result,lgd,margin):
    out=result['results'].copy()
    out['Expected loss (INR)']=out['PD']*out['Exposure proxy (INR)']*lgd
    out['Model-implied net profit (INR)']=out['Exposure proxy (INR)']*((1-out['PD'])*margin-out['PD']*lgd)
    out['Assumed LGD']=lgd
    out['Assumed margin']=margin
    return out
