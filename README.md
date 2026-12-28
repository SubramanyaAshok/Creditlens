# CreditLens — Excel upload and explainable vehicle loan risk

An end-to-end Streamlit research demonstrator for the L&T Vehicle Loan Default project. It uses the original **fitted CatBoost model (238 trees)** and the final frozen Platt parameters, feature columns, risk bands, and policy thresholds from the supplied framework.

## Run locally

Install Python 3.11 or 3.12, extract this ZIP and open a terminal in the `creditlens` folder:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Windows, `py` can be used instead of `python` (or run `run_creditlens.bat`). Streamlit displays a local URL, normally http://localhost:8501. Open it in a browser.

## Using the app

### Upload Excel / CSV
1. Open **Excel upload**, download the input template (CSV opens in Excel), and replace the two fictional examples with anonymized borrower rows. Save as .xlsx or CSV. Alternatively upload an anonymized L&T-format table.
2. The first row must contain headers, and each subsequent row must represent a single vehicle-loan profile. If the original raw date and duration columns are used, dates and months are converted into the engineered features. Extra columns are ignored, including original labels.
3. Upload the file, select the worksheet if applicable, confirm the research-use statement, and click **Analyze uploaded records**. Up to 5,000 records and 20 MB are accepted per upload. Missing mandatory numeric columns block scoring; invalid rows are listed and excluded. Unavailable category codes become Unknown, which is not validated imputation.
4. Inspect loan portfolio metrics, risk-band distribution, assumed LGD/margin scenarios and the scored results. Download the computed CSV in Excel. Select an original worksheet row to compute its individual SHAP explanation.
5. The model does not accept unstructured transaction histories, bank statements or balance sheets unless they have first been converted into the model-required fields using independently verified data.

### Manual profile (still supported)
1. Open Borrower inputs. The initial **synthetic example** is fictional, with editable loan and credit-history fields. Click Analyze credit risk.
2. For a different custom research scenario, select Custom research profile. Complete all relevant numeric fields. Counts of zero must indicate absence of activity, rather than missing data.
3. Open the Risk dashboard tab. It shows the predicted first-EMI default probability, risk band, actual model SHAP log-odds contributions, and financial scenario simulator.
4. Adjust LGD and margin without changing the predicted PD. Download the scenario's summary in JSON or inspect the full feature engineering table.
5. The Model evidence tab reports the original holdout evaluation and important limitations.

### Exact input schema
`engine.py` constructs the exact 42 features in the frozen model order. It computes the two primary-account ratios, two secondary-account indicators, and credit-score-unavailable flag exactly as in the original notebook. Borrower age and credit record ages are entered directly in years and months rather than requiring dates of birth. Enter lender-reported LTV separately (percentage points); it may differ from disbursed amount divided by asset cost. Categorical inputs are strings. Use the exact bureau risk category, and only anonymized dataset-specific operational identifiers, if actually known. Missing category inputs are sent as `Unknown`, an exploratory unseen-category policy; this is not validated imputation. The model was never retrained to support arbitrary real-world applicants.

## Structure

- `app.py`: Streamlit application, user input form and risk dashboard
- `engine.py`: model loading, validation, feature engineering, calibration, SHAP and calculations
- `batch.py`: Excel/CSV schema validation, raw-feature conversion and vectorized scoring
- `batch_tests.py`: tests for Excel ingestion, parity with manual scoring and row validation
- `model/catboost.cbm`: portable export of the provided trained model
- `model/framework.json`: exact metadata, Platt coefficients, risk bins and frozen policy thresholds
- `model/data_dictionary.csv`: supplied data dictionary
- `tests.py`: repeatable inference and formula checks
- `requirements.txt`: Python dependencies
- `.streamlit/config.toml`: visual theme and settings

No pickle loading is required on the app server. The original checkpoint is not altered, and no historical borrower dataset is bundled. Native CatBoost SHAP values are converted to calibrated log-odds with the frozen affine transform. The app's starting example is not a historical borrower. The threshold chart displays the frozen research operating point; the simulator displays a hypothetical break-even threshold, not an automated loan decision.

## Tests

```bash
python tests.py
python batch_tests.py
```

## Deployment

For a public web demo, put the entire extracted project in a Git repository (ensure you are authorized to share the trained model first). Deploy using a Python-capable Streamlit hosting service and select `app.py` as the entry point and `requirements.txt` as the dependency file. Deploy privately first. This ZIP is a runnable project, not a hosted URL.

## Limitations and use

This research prototype is not production credit underwriting software, not a creditworthiness determination, and not a financial recommendation. Its target is first-EMI default; it is not lifetime default. The test AUC is 0.6332, and the calibrated model underestimates observed default rates (18.43% predicted vs 25.59% observed). The output must not be used to approve or deny a loan. Disbursed amount is a proxy for exposure at default; LGD and lending margin are assumptions, so loss and profitability are hypothetical. Operational/demographic features require fairness and compliance checks. Data were collected from previously approved loans in a short historical window, not all applicants. Nothing establishes validity on current or new populations.

Use only synthetic or anonymized scenarios; never enter names, actual document numbers, addresses, or confidential borrower records. The app has no configured database, external API, or account system; a deployed server still processes submitted data, and hosting privacy/security must be reviewed before wider use.
