from __future__ import annotations
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import (CONFIG, DEMO, FEATURES, CATEGORIES, INTERNAL_IDS, LABELS,
                    load_model, analyze, financial_scenario)
from batch import (MAX_ROWS, MAX_BYTES, template_csv, field_guide, workbook_sheets,
                   read_borrower_file, score_borrower_file, scenario_results)

st.set_page_config(page_title='CreditLens | Credit Risk Lab', page_icon='📊', layout='wide',
                   initial_sidebar_state='collapsed')
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:#F4F7FA}
.block-container {max-width:1320px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stMetric"] {background:#fff;border:1px solid #dce5ed;border-radius:18px;padding:20px;min-height:125px}
[data-testid="stMetricLabel"] {color:#51667a;font-weight:600}
[data-testid="stMetricValue"] {color:#142e45;font-weight:700;font-size:2rem}
[data-testid="stTabs"] button {font-size:16px;font-weight:600;padding:15px 18px}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:18px;background:#fff}
.cl-header {background:linear-gradient(115deg,#102b42,#114e57);color:#fff;border-radius:22px;padding:27px 30px;margin-bottom:18px;display:flex;justify-content:space-between;align-items:center;gap:16px}
.cl-header h1 {font-size:2.05rem;line-height:1.2;margin:0;color:#fff;letter-spacing:-.04em}
.cl-header p {color:#c6dee6;margin:.5rem 0 0;font-size:1rem}
.cl-badge {font-size:.85rem;color:#e4faf7;border:1px solid #80c4c0;background:#175964;border-radius:24px;padding:10px 15px;white-space:nowrap}
.cl-sub {font-size:.88rem;color:#62778a}
.cl-note {color:#244358;background:#e9f4f6;border:1px solid #b8dade;padding:12px 16px;border-radius:12px;margin:8px 0 20px}
@media(max-width:600px){.cl-header{display:block;padding:20px}.cl-header h1{font-size:1.65rem}.cl-badge{display:inline-block;margin-top:10px}.block-container{padding-left:1rem;padding-right:1rem}}
</style>
<div class="cl-header"><div><h1>CreditLens</h1><p>Vehicle loan risk · Explainable credit analytics</p></div><span class="cl-badge">Research demonstration</span></div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()

try:
    model=get_model()
except Exception as exc:
    st.error(f'Unable to load the saved native CatBoost model: {exc}')
    st.stop()

if 'result' not in st.session_state:
    st.session_state.result=analyze(model,DEMO)
    st.session_state.scenario='Synthetic example'
    st.session_state.last_profile=dict(DEMO)

RISK_COLORS=['#168155','#65A45F','#D8A329','#DC813C','#C24C4C']
def inr(n):
    # INR with Indian number grouping.
    sign='−' if n<0 else ''
    n=round(abs(float(n)))
    s=str(n)
    tail=s[-3:]; lead=s[:-3]
    pairs=[]
    while lead:
        pairs.insert(0,lead[-2:]);lead=lead[:-2]
    return sign+'₹'+(','.join(pairs)+',' if pairs else '')+tail

def plot_config(fig, height=340):
    fig.update_layout(height=height,paper_bgcolor='#FFFFFF',plot_bgcolor='#FFFFFF',
                      font=dict(family='Arial, sans-serif', color='#10243A',size=13),
                      margin=dict(l=8,r=8,t=20,b=15),showlegend=False)
    return fig

def gauge_figure(prob):
    edges=np.array(CONFIG['risk_bin_edges'])*100
    steps=[dict(range=[edges[i],edges[i+1]],color=RISK_COLORS[i]+'') for i in range(5)]
    fig=go.Figure(go.Indicator(mode='gauge+number',value=prob*100,
       number={'suffix':'%','font':{'size':37,'color':'#142e45'},'valueformat':'.2f'},
       gauge={'axis':{'range':[0,100],'tickmode':'array','tickvals':[0,25,50,75,100],
                       'ticktext':['0','25','50','75','100']},
              'bar':{'color':'#153A52','thickness':.20},'steps':steps,
              'borderwidth':0,'threshold':{'line':{'color':'#10243A','width':4},
                'thickness':.75,'value':CONFIG['policy_thresholds']['Empirical Cost Optimized']*100}}))
    return plot_config(fig,245)

def contribution_figure(factors):
    top=factors.assign(abs=factors['Contribution'].abs()).nlargest(10,'abs').sort_values('Contribution')
    fig=go.Figure(go.Bar(y=top['Label'],x=top['Contribution'],orientation='h',
          marker_color=['#C44E52' if x>0 else '#07877B' for x in top.Contribution],
          text=[f'{v:+.3f}' for v in top.Contribution],textposition='outside',cliponaxis=False,
          customdata=top['Value'].astype(str),
          hovertemplate='%{y}<br>Input: %{customdata}<br>Contribution: %{x:.4f}<extra></extra>'))
    fig.update_xaxes(title='Contribution to calibrated log-odds',zeroline=True,zerolinecolor='#7B8D9C',gridcolor='#E4EBF0')
    fig.update_yaxes(automargin=True)
    limit=max(.1,top.Contribution.abs().max()*1.26)
    fig.update_xaxes(range=[-limit,limit])
    return plot_config(fig,400)

def form_num(d,f,*,min_value=0.0,max_value=None,step=1.0,integer=False,key_suffix=''):
    conv=int if integer else float
    kwargs=dict(min_value=conv(min_value),value=conv(d[f]),step=conv(step),key=key_suffix+f)
    if max_value is not None: kwargs['max_value']=conv(max_value)
    if not integer: kwargs['format']='%.2f'
    return st.number_input(LABELS.get(f,f),**kwargs)

st.caption('Built with the frozen CatBoost + Platt Scaling framework from the L&T vehicle loan dataset (2018). Predicts first-EMI default, not lifetime credit default.')
batch_tab,profile_tab,dash_tab,evidence_tab=st.tabs(['Excel upload','Borrower inputs','Risk dashboard','Model evidence'])


with batch_tab:
    st.subheader('Upload borrower financial history')
    st.write('Analyze one or many anonymized vehicle-loan profiles directly from an Excel file. Each row must describe a single loan application using the L&T model input fields.')
    with st.container(border=True):
        c1,c2=st.columns([1.7,1])
        with c1:
            st.markdown('#### 1. Prepare your file')
            st.write('Use the original L&T dataset columns or download our Excel-compatible input template. The template contains **two fictional example rows**; replace or remove them before analyzing your own scenarios.')
            st.caption('The template is a CSV that opens in Excel; save it as .xlsx if preferred. The first row must contain column names. Extra columns, including loan_default, are ignored.')
        with c2:
            st.download_button('Download input template (CSV)',template_csv(),file_name='creditlens_input_template.csv',mime='text/csv',type='primary',width='stretch')
            st.download_button('Download column guide (CSV)',field_guide().to_csv(index=False).encode('utf-8-sig'),file_name='creditlens_column_guide.csv',mime='text/csv',width='stretch')
        with st.expander('Required input columns and formatting'):
            st.dataframe(field_guide(),hide_index=True,width='stretch',column_config={'Input guidance':st.column_config.TextColumn(width='large')})
    st.warning('A regular bank statement, transaction list, or income-and-expense ledger alone does not provide the credit-bureau, collateral and account features this model requires. Such files cannot be reliably scored without additional data. Do not upload names, personal addresses, actual document numbers, or confidential borrower records.')
    with st.container(border=True):
        st.markdown('#### 2. Upload your file')
        uploaded=st.file_uploader('Excel workbook or CSV',type=['xlsx','csv'],key='financial_upload',
                                  help=f'Maximum {MAX_ROWS:,} borrower rows and {MAX_BYTES//1024//1024} MB per file.')
        parsed=None
        current_key=None
        if uploaded is not None:
            payload=uploaded.getvalue()
            try:
                sheets=workbook_sheets(payload,uploaded.name)
                file_hash=hashlib.sha256(payload).hexdigest()
                chosen=st.selectbox('Worksheet to analyze',sheets,key='sheet_'+file_hash[:16]) if len(sheets)>1 else sheets[0]
                current_key=(file_hash,chosen)
                parsed=read_borrower_file(payload,uploaded.name,chosen)
                st.caption(f'{len(parsed):,} nonblank records detected · {len(parsed.columns)} columns')
                from batch import missing_required_columns
                missing=missing_required_columns(parsed)
                if missing:
                    st.error('Missing required numeric fields: '+', '.join(missing)+'.')
                elif [c for c in CATEGORIES if c not in parsed.columns]:
                    st.info('Missing category columns will be explicitly treated as Unknown. This is an exploratory fallback, not validated missing-value treatment.')
                confirmed_upload=st.checkbox('I have checked the required fields, removed personal identifiers, and understand this is a research demonstration.',key='confirm_'+file_hash[:16])
                if st.button('Analyze uploaded records',type='primary',disabled=bool(missing or not confirmed_upload),width='stretch',key='run_batch'):
                    try:
                        with st.spinner('Validating records and calculating frozen model predictions…'):
                            st.session_state.batch_result=score_borrower_file(model,parsed)
                            st.session_state.batch_key=current_key
                        st.success('Batch analysis complete. See your results below.')
                    except (ValueError,TypeError) as exc:
                        st.error(str(exc))
            except Exception as exc:
                st.error('Could not read the file: '+str(exc))
        if uploaded is None or (st.session_state.get('batch_key') is not None and current_key!=st.session_state.get('batch_key')):
            st.session_state.pop('batch_result',None)
            st.session_state.pop('batch_key',None)
            st.session_state.pop('batch_shap',None)
    br=st.session_state.get('batch_result')
    if br is not None and st.session_state.get('batch_key')==current_key:
        valid_n=len(br['results'])
        invalid_n=len(br['errors'])
        st.subheader('Portfolio dashboard')
        if invalid_n:
            st.warning(f'{invalid_n:,} of {br["total_rows"]:,} records could not be scored. All portfolio metrics below exclude invalid records.')
            with st.expander('Validation issues by original file row',expanded=not valid_n):
                st.dataframe(br['errors'],hide_index=True,width='stretch')
                st.download_button('Download validation errors (CSV)',br['errors'].to_csv(index=False).encode('utf-8-sig'),file_name='creditlens_validation_errors.csv',mime='text/csv')
        if valid_n:
            st.caption('These are model-implied estimates of first-EMI risk for the uploaded valid records, not observed future losses or loan recommendations.')
            c1,c2=st.columns(2)
            with c1: batch_lgd=st.slider('Portfolio assumed LGD (%)',0,100,int(CONFIG['lgd']*100),5,key='batch_lgd')/100
            with c2: batch_margin=st.slider('Portfolio assumed net lending margin (%)',0,30,int(CONFIG['profit_margin']*100),1,key='batch_margin')/100
            table=scenario_results(br,batch_lgd,batch_margin)
            pd_mean=float(table['PD'].mean())
            columns=st.columns(4)
            columns[0].metric('Valid records',f'{valid_n:,}')
            columns[1].metric('Mean estimated PD',f'{pd_mean:.2%}')
            columns[2].metric('Expected default count',f'{table["PD"].sum():,.2f}')
            columns[3].metric('Loan exposure (proxy)',inr(table['Exposure proxy (INR)'].sum()))
            columns=st.columns(3)
            columns[0].metric('Scenario expected loss',inr(table['Expected loss (INR)'].sum()))
            columns[1].metric('Scenario expected net profit',inr(table['Model-implied net profit (INR)'].sum()))
            columns[2].metric('Rows with unknown categories',f'{(table["Unknown categories"]>0).sum():,}')
            left,right=st.columns(2,gap='large')
            with left:
                with st.container(border=True):
                    st.markdown('#### Borrower distribution by risk band')
                    counts=table['Risk band'].value_counts().reindex(CONFIG['risk_labels'],fill_value=0)
                    fig=go.Figure(go.Bar(x=counts.index,y=counts.values,marker_color=RISK_COLORS,
                                          text=counts.values,textposition='outside',cliponaxis=False))
                    fig.update_yaxes(title='Valid borrower records',gridcolor='#E4EBF0',
                                     range=[0,max(1,counts.max()*1.2)])
                    st.plotly_chart(plot_config(fig,320),width='stretch',config={'displayModeBar':False})
            with right:
                with st.container(border=True):
                    st.markdown('#### Estimated loss by risk band')
                    losses=table.groupby('Risk band')['Expected loss (INR)'].sum().reindex(CONFIG['risk_labels'],fill_value=0)
                    fig=go.Figure(go.Bar(x=losses.index,y=losses.values,marker_color=RISK_COLORS,
                                          text=[inr(v) for v in losses.values],textposition='outside',cliponaxis=False))
                    fig.update_yaxes(title='Scenario loss (INR)',gridcolor='#E4EBF0',
                                     range=[0,max(1,losses.max()*1.3)])
                    st.plotly_chart(plot_config(fig,320),width='stretch',config={'displayModeBar':False})
            st.markdown('#### Scored borrower records')
            show=table.copy()
            show['PD (%)']=show.pop('PD')*100
            show['Raw score (%)']=show.pop('Raw score')*100
            show=show[['File row','Risk band','PD (%)','Raw score (%)','Exposure proxy (INR)',
                       'Expected loss (INR)','Model-implied net profit (INR)','Unknown categories']]
            st.dataframe(show.sort_values('File row').round(4),hide_index=True,width='stretch')
            export=table.copy()
            export['PD (%)']=export.pop('PD')*100
            export['Raw score (%)']=export.pop('Raw score')*100
            st.download_button('Download complete scored results (CSV)',export.round(8).to_csv(index=False).encode('utf-8-sig'),file_name='creditlens_scored_portfolio.csv',mime='text/csv',type='primary')
            st.divider()
            st.subheader('Explain an individual borrower')
            st.caption('Select an original file row to calculate fresh SHAP contributions from the frozen CatBoost model. All values below correspond to that row.')
            chosen_row=st.selectbox('Borrower record (original file row)',table['File row'].tolist(),format_func=lambda x:f'Row {x}',key='explain_'+current_key[0][:12]+'_'+str(current_key[1]))
            cache_key=(current_key,chosen_row)
            if st.session_state.get('batch_shap',{}).get('key')!=cache_key:
                st.session_state.batch_shap={'key':cache_key,'result':analyze(model,br['inputs'].loc[chosen_row].to_dict())}
            rr=st.session_state.batch_shap['result']
            selected=table.loc[table['File row']==chosen_row].iloc[0]
            a,b,c=st.columns(3)
            a.metric('Calibrated PD',f'{rr["pd"]:.2%}')
            b.metric('Risk band',rr['category'])
            c.metric('Scenario expected loss',inr(selected['Expected loss (INR)']))
            if rr['unknown']:
                st.warning('Unknown categories for this record: '+', '.join(LABELS.get(f,f) for f in rr['unknown'])+'.')
            l,r=st.columns([1,1.35],gap='large')
            with l:
                with st.container(border=True):
                    st.markdown('#### Predicted default probability')
                    st.plotly_chart(gauge_figure(rr['pd']),width='stretch',config={'displayModeBar':False},key='batch_gauge')
                    st.caption('Frozen risk bands and 17.60% reference threshold are research operating points.')
            with r:
                with st.container(border=True):
                    st.markdown('#### SHAP factors behind the prediction')
                    st.plotly_chart(contribution_figure(rr['factors']),width='stretch',config={'displayModeBar':False},key='batch_factors')
                    st.caption('Red increases and teal decreases calibrated log-odds relative to the baseline; these are not percentage-point or causal effects.')
            with st.expander('All individual feature contributions'):
                factors=rr['factors'][['Label','Value','Contribution']].copy()
                factors['Value']=factors['Value'].astype(str)
                st.dataframe(factors.sort_values('Contribution',ascending=False),hide_index=True,width='stretch')
                st.caption(f'Calibrated SHAP reconstruction error: {rr["reconstruction_error"]:.2e}')
            st.caption('The test population exhibited significant calibration underestimation. Scenario financial values are hypothetical and should not be used for live underwriting.')
        else:
            st.error('No valid records were scored. Correct the row-level validation issues and upload the corrected file.')
        if st.button('Clear uploaded analysis',key='clear_batch'):
            st.session_state.pop('batch_result',None)
            st.session_state.pop('batch_key',None)
            st.session_state.pop('batch_shap',None)
            st.rerun()


with profile_tab:
    st.subheader('Borrower information')
    st.write('Enter a hypothetical or anonymized lending scenario. The model uses 42 engineered inputs; five are calculated automatically.')
    mode=st.radio('Input mode',['Synthetic example','Custom research profile'],horizontal=True,key='mode')
    demo=mode=='Synthetic example'
    d=dict(DEMO) if demo else {f:('' if f in CATEGORIES else 0) for f in DEMO}
    if not demo: d.update({'Borrower_Age':30.0,'Employment.Type':'Unknown'})
    if st.session_state.scenario==mode:
        d.update(st.session_state.last_profile)
    prefix='demo_' if demo else 'custom_'
    st.info('Synthetic mode starts with a fictional profile, not a customer record. In custom mode, zeros must represent real absence of credit activity, not missing information. Do not enter names, Aadhaar numbers, addresses, or other personal identifiers.')
    with st.form('borrower_form_'+prefix,clear_on_submit=False):
        data={}
        with st.container(border=True):
            st.markdown('#### Loan and borrower profile')
            c1,c2,c3=st.columns(3)
            with c1:
                data['disbursed_amount']=form_num(d,'disbursed_amount',step=1000,key_suffix=prefix)
                data['Borrower_Age']=form_num(d,'Borrower_Age',min_value=18,max_value=100,step=1,key_suffix=prefix)
            with c2:
                data['asset_cost']=form_num(d,'asset_cost',step=1000,key_suffix=prefix)
                data['Employment.Type']=st.selectbox('Employment type',['Salaried','Self employed','Unknown'],
                    index=['Salaried','Self employed','Unknown'].index(d['Employment.Type']) if d['Employment.Type'] in ['Salaried','Self employed','Unknown'] else 2,key=prefix+'employment')
            with c3:
                data['ltv']=form_num(d,'ltv',max_value=200,step=1,key_suffix=prefix)
                st.caption('Enter lender-reported LTV in percentage points, e.g. 80 for 80%.')
        with st.container(border=True):
            st.markdown('#### Credit bureau and history')
            c1,c2,c3=st.columns(3)
            with c1:
                data['PERFORM_CNS.SCORE']=form_num(d,'PERFORM_CNS.SCORE',max_value=900,integer=True,step=1,key_suffix=prefix)
                data['AVERAGE_ACCT_AGE_MONTHS']=form_num(d,'AVERAGE_ACCT_AGE_MONTHS',integer=True,key_suffix=prefix)
            with c2:
                data['PERFORM_CNS.SCORE.DESCRIPTION']=st.text_input('Exact bureau score description',value=d['PERFORM_CNS.SCORE.DESCRIPTION'],placeholder='Unknown if unavailable',key=prefix+'desc')
                data['CREDIT_HISTORY_MONTHS']=form_num(d,'CREDIT_HISTORY_MONTHS',integer=True,key_suffix=prefix)
            with c3:
                data['NEW.ACCTS.IN.LAST.SIX.MONTHS']=form_num(d,'NEW.ACCTS.IN.LAST.SIX.MONTHS',integer=True,key_suffix=prefix)
                data['DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS']=form_num(d,'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS',integer=True,key_suffix=prefix)
                data['NO.OF_INQUIRIES']=form_num(d,'NO.OF_INQUIRIES',integer=True,key_suffix=prefix)
            st.caption('Score 0 means no score available. Exact historical strings such as “C-Very Low Risk” or “No Bureau History Available” may be used only when known; do not infer a bureau category from a score.')
        for pfx,title,inst in [('PRI','Primary credit accounts','PRIMARY.INSTAL.AMT'),('SEC','Secondary credit accounts (co-applicant / guarantor)','SEC.INSTAL.AMT')]:
            with st.expander(title,expanded=pfx=='PRI'):
                c1,c2,c3=st.columns(3)
                with c1:
                    for key in ['NO.OF.ACCTS','ACTIVE.ACCTS','OVERDUE.ACCTS']:
                        f=pfx+'.'+key
                        data[f]=form_num(d,f,integer=True,key_suffix=prefix)
                with c2:
                    for key in ['CURRENT.BALANCE','SANCTIONED.AMOUNT']:
                        f=pfx+'.'+key
                        data[f]=form_num(d,f,step=1000,key_suffix=prefix)
                with c3:
                    f=pfx+'.DISBURSED.AMOUNT'
                    data[f]=form_num(d,f,step=1000,key_suffix=prefix)
                    data[inst]=form_num(d,inst,step=100,key_suffix=prefix)
        with st.expander('Lender-specific category codes',expanded=False):
            st.warning('These codes are dataset-specific categorical identifiers, not public PIN codes or IDs. Leave unknown codes blank. An unseen category is handled by CatBoost, but can reduce reliability; this is not equivalent to validated imputation.')
            a1,a2,a3=st.columns(3)
            for i,f in enumerate(INTERNAL_IDS):
                with [a1,a2,a3][i%3]:
                    data[f]=st.text_input(LABELS[f],value=d[f],placeholder='Unknown',key=prefix+f)
        with st.expander('Document availability flags',expanded=False):
            st.caption('Indicate whether a document was shared, not its number or content.')
            c1,c2,c3=st.columns(3)
            for i,f in enumerate(['Aadhar_flag','PAN_flag','VoterID_flag','Driving_flag','Passport_flag']):
                with [c1,c2,c3][i%3]:
                    data[f]=int(st.checkbox(LABELS[f],value=bool(d[f]),key=prefix+f))
        if not demo:
            confirmed=st.checkbox('I understand this is an educational research scenario, the numeric entries are complete, and I have not entered personal identifiers.',key='confirm_custom')
        else:
            confirmed=True
        submitted=st.form_submit_button('Analyze credit risk',type='primary',width='stretch')
        if submitted:
            if not confirmed:
                st.error('Confirm the research-use statement and review your inputs.')
            else:
                try:
                    st.session_state.result=analyze(model,data)
                    st.session_state.last_profile=dict(data)
                    st.session_state.scenario=mode
                    st.success('Analysis complete. Open the Risk dashboard tab to review the computed results.')
                except (ValueError,TypeError) as e:
                    st.error(str(e))

with dash_tab:
    r=st.session_state.result
    X=r['inputs']; profile=st.session_state.last_profile
    prob=r['pd']; exposure=float(X.iloc[0]['disbursed_amount'])
    threshold=CONFIG['policy_thresholds']['Empirical Cost Optimized']
    st.subheader('Risk assessment')
    st.markdown(f'<div class="cl-note"><strong>{st.session_state.scenario}</strong> · Model-estimated first-EMI default risk. The dashboard is not a credit approval or personalized financial recommendation.</div>',unsafe_allow_html=True)
    if r['unknown']:
        st.warning('Unknown categories in this scenario: '+', '.join(LABELS.get(f,f) for f in r['unknown'])+'. Model reliability may be lower for unseen or unavailable codes.')
    cols=st.columns(3)
    cols[0].metric('Calibrated probability of default',f'{prob*100:.2f}%')
    cols[1].metric('Risk band',r['category'])
    cols[2].metric('Loan exposure (proxy)',inr(exposure))
    left,right=st.columns([1.0,1.35],gap='large')
    with left:
        with st.container(border=True):
            st.markdown('#### Predicted default risk')
            st.plotly_chart(gauge_figure(prob),width='stretch',config={'displayModeBar':False})
            st.caption('Dark marker: frozen 17.60% research threshold. Risk bands are development quantiles, not industry standards.')
            st.write(f'**Raw CatBoost score:** {r["raw"]*100:.2f}%')
            st.write(f'**Platt-calibrated estimate:** {prob*100:.2f}%')
            st.caption('Calibration reduces class-weighting distortion; it does not eliminate temporal underestimation.')
    with right:
        with st.container(border=True):
            st.markdown('#### Factors behind this prediction')
            st.plotly_chart(contribution_figure(r['factors']),width='stretch',config={'displayModeBar':False})
            st.caption('Red increases and teal decreases the model score relative to its baseline. Magnitudes are calibrated log-odds, not percentage points or causal effects.')
    st.subheader('Financial scenario simulator')
    st.caption('Change hypothetical LGD and lending margin to explore model-implied values. Exposure is proxied by disbursed amount; the dataset has no actual recovery or profit figures.')
    c1,c2=st.columns(2)
    with c1: lgd=st.slider('Assumed loss given default (%)',0,100,int(CONFIG['lgd']*100),step=5)/100
    with c2: margin=st.slider('Assumed net lending margin (%)',0,30,int(CONFIG['profit_margin']*100),step=1)/100
    s=financial_scenario(prob,exposure,lgd,margin)
    c1,c2,c3=st.columns(3)
    c1.metric('Model-implied expected loss',inr(s['expected_loss']))
    c2.metric('Model-implied net profit',inr(s['expected_profit']))
    c3.metric('Theoretical break-even PD',f'{s["threshold"]*100:.2f}%' if s['threshold'] is not None else 'N/A')
    st.caption('The break-even comparison assumes accurate PD and fixed loss severity/margin. In the holdout, model-based threshold policies were still loss-making under the base assumptions. No automatic approval or rejection is recommended.')
    with st.expander('All model factor contributions'):
        ft=r['factors'].copy()
        ft['Value']=ft['Value'].astype(str)
        ft=ft[['Label','Value','Contribution']].sort_values('Contribution',ascending=False)
        st.dataframe(ft,hide_index=True,width='stretch',column_config={'Contribution':st.column_config.NumberColumn(format='%.5f')})
        st.write(f'Calibrated baseline log-odds: `{r["base"]:.6f}` · Final log-odds: `{r["calibrated_score"]:.6f}`')
        st.caption(f'SHAP probability reconstruction error: {r["reconstruction_error"]:.2e}'+('' if r['exact'] else ' (probability clipping limits exact reconstruction).'))
    with st.expander('Feature engineering and profile used'):
        engineered=X.T.reset_index()
        engineered.columns=['Model feature','Value']
        engineered['Value']=engineered['Value'].astype(str)
        st.dataframe(engineered,hide_index=True,width='stretch')
    # Download computed summary without operational identifiers or sensitive input values.
    export={'scenario':st.session_state.scenario,'estimated_first_emi_pd':prob,'risk_band':r['category'],
            'loan_exposure_proxy':exposure,'assumed_lgd':lgd,'assumed_margin':margin,**s,
            'factors':[{'feature':f,'calibrated_log_odds_contribution':float(v)} for f,v in zip(r['factors'].Feature,r['factors'].Contribution)],
            'limitations':'Research simulation; not credit advice. Model underestimates out-of-time risk; actual LGD and profit are unknown.'}
    st.download_button('Export research summary (JSON)',json.dumps(export,indent=2),file_name='creditlens_risk_summary.json',mime='application/json')

with evidence_tab:
    st.subheader('Model evidence')
    st.write('Frozen trained model and results reported in the original notebook. No retraining or adjustment using the October test outcomes.')
    c1,c2,c3=st.columns(3)
    c1.metric('Out-of-time ROC-AUC','0.6332')
    c2.metric('Test observations','50,653')
    c3.metric('Model fit observations','21,845')
    st.markdown('#### Calibration limitation')
    c1,c2=st.columns(2)
    c1.metric('Observed test default rate','25.59%')
    c2.metric('Mean calibrated test PD','18.43%')
    st.error('The model underestimated October default risk by 7.16 percentage points and outcome-based loss proxy by 28.53%. Its discrimination is modest; this demonstration is not suitable for live lending decisions.')
    st.markdown('#### Frozen model specification')
    st.dataframe(pd.DataFrame([
        ('Algorithm','CatBoost'),('Fitted trees','238'),('Depth','6'),('Learning rate','0.05'),
        ('Class weights','Balanced'),('Calibration','Platt scaling'),('Input features','42'),
        ('Label delay','30 days (assumed)'),('Target','First-EMI payment default'),
        ('Test period','23–31 October 2018')
    ],columns=['Component','Value']),hide_index=True,width='stretch')
    st.markdown('#### Feature drift and governance')
    st.write('Branch ID, employee ID, supplier ID and pincode ID together accounted for about 20.19% of normalized SHAP importance and showed moderate or significant CSI drift. These and demographic/document features require fairness and compliance review. Stable score PSI does not establish stable calibration.')
    st.markdown('#### Financial assumptions and data limitations')
    st.write('Loss and profit are hypothetical scenario calculations, not observed outcomes. The model was fitted on previously disbursed vehicle loans, not a representative applicant population. No borrower income, repayment schedule, actual recovery, or lifetime default label is available.')
    with st.expander('Original data dictionary'):
        st.dataframe(pd.read_csv(Path(__file__).resolve().parent/'model'/'data_dictionary.csv').drop(columns=['Unnamed: 0','Unnamed: 2'],errors='ignore'),width='stretch',hide_index=True)

st.divider()
st.caption('CreditLens · Educational research prototype · Inputs are processed in this app session; no database or external API is configured. Use synthetic or anonymized scenarios only.')
