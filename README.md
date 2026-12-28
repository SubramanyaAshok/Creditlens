# CreditLens | Explainable Vehicle Loan Risk Analysis

CreditLens is a Streamlit application developed as part of the L&T Vehicle Loan Default Prediction project. The application allows users to upload borrower financial data through Excel or CSV files and analyse their credit risk.

It uses the original trained CatBoost model with 238 trees, along with the final Platt calibration parameters, selected features, risk categories and policy thresholds. SHAP is integrated into the application to explain the factors contributing to individual risk predictions.

## 1. Running the Application Locally

Install Python 3.11 or 3.12, extract the ZIP file and open the terminal inside the `creditlens` folder.

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

Windows users can use `py` instead of `python` or directly run the `run_creditlens.bat` file.

Once the application starts, open the local URL displayed in the terminal. The default URL is http://localhost:8501.

## 2. Using the Application

### 2.1 Excel or CSV Upload

1. Open the Excel Upload section and download the provided input template. The template contains two fictional borrower profiles for reference.

2. Replace the sample records with anonymized borrower data and save the file in Excel (.xlsx) or CSV format. Users can also upload data following the original L&T dataset format.

3. Ensure that the first row contains the column names and each subsequent row represents an individual borrower profile.

4. If the uploaded file contains the original date and credit history duration columns, the application automatically converts them into the required engineered features. Additional columns, including the original target variable, are ignored.

5. Upload the file, select the worksheet if required, confirm the research use statement and click **Analyze uploaded records**.

6. The application supports up to 5,000 records and a maximum file size of 20 MB per upload. Records containing invalid values are identified and excluded from the analysis. Missing mandatory numerical columns prevent the model from generating predictions.

7. Once the analysis is complete, users can view the overall portfolio metrics, risk distribution, predicted default probabilities and financial scenarios based on the assumed LGD and lending margin.

8. The results can be downloaded as a CSV file. Users can also select an individual record from the original worksheet to understand its risk factors through SHAP analysis.

The application does not directly process bank statements, transaction histories or balance sheets. Such data must first be converted into the required input features using independently verified information.

### 2.2 Manual Borrower Profile

Users can also analyse individual borrower profiles without uploading a file.

1. Open the Borrower Inputs section. A fictional borrower profile is provided by default to demonstrate the application.

2. Modify the loan details, credit history and other financial parameters or select Custom Research Profile to enter a different borrower profile.

3. Complete the required numerical fields and click **Analyze credit risk**. A value of zero should represent the actual absence of financial activity and not missing information.

4. Open the Risk Dashboard to view the predicted first EMI default probability, assigned risk category, SHAP contributions in log odds and financial scenario analysis.

5. Adjust the Loss Given Default (LGD) and lending margin to understand how different financial assumptions affect the expected loss and profitability. Changing these parameters does not affect the predicted Probability of Default (PD).

6. Download the scenario summary in JSON format or inspect the complete feature engineering table.

7. The Model Evidence section contains the original model evaluation results and limitations.

## 3. Input Features and Data Processing

The `engine.py` file generates the exact 42 features required by the trained CatBoost model and maintains their original order.

The feature engineering process follows the methodology used during model development. It includes the calculation of primary account ratios, secondary account indicators and credit score availability.

Borrower age is entered in years, while average account age and credit history duration are entered in months. This removes the need to collect actual dates of birth.

The Loan to Value (LTV) ratio is entered separately as a percentage since the lender reported LTV may differ from the ratio calculated using the disbursed amount and asset cost.

Categorical features are processed as strings. Users should provide the original bureau risk category and anonymized operational identifiers wherever available.

Missing categorical values are assigned to the `Unknown` category. This is an exploratory approach to handling unseen categories and has not been validated as an imputation method.

The original model has not been retrained for new borrower populations or general credit risk assessment.

## 4. Project Structure

| File | Description |
|---|---|
| `app.py` | Main Streamlit application, borrower input interface and risk dashboard |
| `engine.py` | Model loading, data validation, feature engineering, calibration, SHAP analysis and financial calculations |
| `batch.py` | Excel and CSV processing, input validation, feature conversion and batch predictions |
| `batch_tests.py` | Tests for file processing, row validation and consistency between manual and batch predictions |
| `model/catboost.cbm` | Original trained CatBoost model exported in a portable format |
| `model/framework.json` | Model metadata, calibration coefficients, risk categories and policy thresholds |
| `model/data_dictionary.csv` | Description of the features in the original dataset |
| `tests.py` | Tests for model predictions and financial calculations |
| `requirements.txt` | Required Python libraries and dependencies |
| `.streamlit/config.toml` | Application theme and configuration |

The application does not require pickle loading on the server. The original model checkpoint remains unchanged, and the historical borrower dataset is not included in the application.

CatBoost SHAP values are converted into calibrated log odds using the original Platt calibration parameters. This allows users to understand how individual features contribute to the final risk prediction.

The threshold displayed in the risk dashboard is based on the operating point selected during the original research project. The financial simulator calculates a hypothetical break even threshold based on user assumptions. Neither threshold is intended to automate loan approval decisions.

## 5. Testing

The following commands can be used to test the application:

```bash
python tests.py
python batch_tests.py
```

These tests check model predictions, financial calculations, input validation, Excel processing and consistency between individual and batch predictions.

## 6. Deployment

The application can be deployed using Streamlit Community Cloud or another hosting platform that supports Python.

1. Create a GitHub repository and upload the complete project folder. Ensure that you have permission to share the trained model before uploading it to a public repository.

2. Connect the GitHub repository to the Streamlit hosting platform.

3. Select `app.py` as the main application file.

4. Ensure that `requirements.txt` is included in the repository so that the required dependencies are installed automatically.

5. Deploy and test the application privately before making it publicly accessible.

The provided ZIP file contains the complete runnable project and does not include an already hosted application.

## 7. Model Performance

The application uses the final CatBoost model developed during the original research project.

| Evaluation Metric | Value |
|---|---:|
| Number of trees | 238 |
| Number of input features | 42 |
| Test ROC AUC | 0.6332 |
| Average calibrated default probability | 18.43% |
| Observed default rate | 25.59% |

The difference between the predicted and observed default rates indicates that the calibrated model underestimates the actual default rate on the test dataset.

## 8. Limitations

1. The model predicts the probability of first EMI default and does not estimate the probability of default over the entire loan tenure.

2. The model was trained on historical data collected from previously approved vehicle loans within a limited period. Its performance on current borrowers and different populations has not been established.

3. The disbursed loan amount is used as an approximation of Exposure at Default (EAD).

4. Loss Given Default and lending margin are based on user assumptions. Therefore, the expected loss and profitability calculations represent hypothetical financial scenarios.

5. Operational and demographic features require further evaluation for fairness, potential bias and regulatory compliance.

6. The treatment of missing categorical values and unseen categories requires further validation.

7. The model has limitations in both predictive performance and probability calibration.

CreditLens is a research prototype developed to demonstrate the application of machine learning, explainable AI and financial risk analytics in vehicle loan default prediction. It is not intended to replace professional credit assessment or production underwriting systems. The predictions must not be used to approve or reject loan applications or as financial recommendations.

## 9. Data Privacy

Users should only upload synthetic or anonymized borrower data. Personal information such as names, addresses, identification numbers and confidential financial records should not be entered into the application.

The application does not have a configured database, external API or user account system. However, uploaded data is processed on the server hosting the application. Appropriate privacy and security measures must be reviewed before using the application with sensitive financial information or making it available for wider use.

**Live demo ** - https://creditlens-risk-analytics.streamlit.app/

