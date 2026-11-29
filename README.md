# SP-buy Fraud Detection and MLOps Pipeline

This project detects fraudulent SP-buy orders and automates data ingestion, cleaning and model retraining.

The system uses:
- **AWS RDS MySQL** for cleaned customer, order and label records.
- **Prefect** to orchestrate ingestion and retraining.
- **MLflow on AWS Elastic Beanstalk** for experiment tracking and model management.
- **Amazon S3** for MLflow artifacts and SQLite metadata checkpoints.

## Project structure

| File or folder | Purpose |
|---|---|
| `EDA & Data Preparation.ipynb` | Explore historical data, clean records, engineer features and export the prepared dataset. |
| `data_cleaning.py` | Reusable CSV-loading and cleaning functions. |
| `load_rds.py` | Check RDS connectivity and load cleaned records using upserts. |
| `sql/schema.sql` | Create the database tables, keys and relationships. |
| `sql/verify_load.sql` | Validate stored records and relationships. |
| `compiled_models.py` | Run all six team workflows directly, or only the models selected through Prefect, and log results to MLflow. |
| `model_training_elva.py` | Elva’s model-training workflow. |
| `model_training_jonathan.py` | Jonathan’s model-training workflow. |
| `model_training_micole.py` | Micole’s model-training workflow. |
| `pipelines/etl_pipeline.py` | Prefect ingestion and optional retraining flow. |
| `pipelines/data_preparation.py` | Validate incoming schemas and build training features. |
| `pipelines/database.py` | Query database counts, validate label relationships and retrieve labelled history. |
| `pipelines/training.py` | Build a training snapshot from RDS history and launch team training. |
| `pipelines/run_team_training.py` | Execute the compiled trainer and attach ETL lineage tags to MLflow runs. |
| `deploy_mlflow_aws/` | MLflow Docker deployment and persistence configuration. |
| `deploy_prefect_aws/` | Hosted Prefect server, Caddy HTTPS proxy and persistence configuration. |
| `data/` | Historical CSVs and the prepared modelling dataset. |

## 1. Install dependencies

Run these commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use the same virtual environment when running the project scripts.

## 2. Configure the environment

Create a private `.env` file in the repository root.

Example:

```dotenv
# RDS connection
RDS_HOST=<RDS_ENDPOINT>
RDS_PORT=3306
RDS_USER=<DATABASE_USERNAME>
RDS_PASSWORD=<DATABASE_PASSWORD>
RDS_DATABASE=sp_buy_datatracker
RDS_SSL_CA=C:/path/to/global-bundle.pem

# MLflow
MLFLOW_TRACKING_URI=http://spbuy-mlflow-env.eba-phhmammm.us-east-1.elasticbeanstalk.com/
MLFLOW_EXPERIMENT_NAME=SP-Buy-Fraud-Detection
FRAUD_DATA_PATH=data/base_processed.csv
LOG_MODEL_ARTIFACTS=1
TRAINING_OUTPUT_DIR=training_results

# Shared Prefect server
PREFECT_API_URL=https://sp-buy-prefect-group1.us-east-1.elasticbeanstalk.com/api
PREFECT_API_AUTH_STRING=<USERNAME>:<PASSWORD>
```

Replace the placeholders with the current environment’s settings. Update resource addresses if the AWS lab environment changes.

Keep `.env` excluded from Git.

### Model artifact logging

For direct model-training runs, `LOG_MODEL_ARTIFACTS` controls model-file uploads:

| Value | Behaviour |
|---|---|
| `1` | Log model artifacts as well as experiment parameters and metrics. |
| `0` | Skip model-file uploads while retaining experiment parameter and metric logging. |

For Prefect ETL runs, `pipelines/training.py` currently sets `LOG_MODEL_ARTIFACTS="0"` in the training subprocess. ETL model runs therefore record parameters and metrics without uploading the fitted model files, regardless of the root `.env` value. The comparison summary CSV is still uploaded as an artifact.

To enable model-file uploads during ETL, change that subprocess setting in `pipelines/training.py`; changing `.env` alone does not override it. A setting on the remote MLflow server does not override a separate runner.

With `load_dotenv()`, existing process environment variables take priority over `.env`. The `dotenv run` commands below explicitly load `.env` for the launched process. Restart the runner after changing code or configuration.

## 3. Explore and prepare historical data

Open `EDA & Data Preparation.ipynb`.

1. Set `DATA_DIR` to the folder containing:
   - `customers_base.csv`
   - `orders_base.csv`
   - `labels_base.csv`
2. Run the notebook from top to bottom.
3. The final cell exports `base_processed.csv` to the notebook kernel’s working directory.
4. Place the exported file under `data/`, or update `FRAUD_DATA_PATH` to its location.

### Cleaning and feature preparation

The preparation workflow:
- Trims and uppercases country codes.
- Preserves identifiers as text.
- Parses mixed date formats.
- Standardises mobile verification values.
- Validates required keys, dates and fraud labels.
- Removes identical duplicates and excludes conflicting duplicate keys.
- Standardises payment and collection categories.
- Retains valid large numeric values.
- Audits labels that cannot match both parent tables.
- Creates days since first order, value per item and order weekday.
- Uses `Unknown` for missing payment methods in the modelling dataset.
- Excludes refund and customer snapshot fields from model inputs to reduce future-information leakage.

Learned preprocessing, including imputation, encoding and scaling, is fitted within the model-training workflows after splitting.

## 4. Set up and load RDS

### Create the database structure

For a fresh database, execute `sql/schema.sql` through MySQL Workbench.

Configure the RDS security group to allow MySQL traffic on port `3306` from the workstation or runner that needs database access.

### Verify connectivity

```powershell
python load_rds.py --check
```

Expected result:

```text
Python connection to MySQL verified.
```

### Load the historical CSVs

```powershell
python load_rds.py --customers "data/customers_base.csv" --orders "data/orders_base.csv" --labels "data/labels_base.csv"
```

`load_rds.py` calls `data_cleaning.py` automatically. The cleaning module does not need to be run separately.

Customers and orders are loaded before labels. Labels are checked against both parent tables.

### Historical verification results

| Table | Stored records |
|---|---:|
| Customers | 901,312 |
| Orders | 949,889 |
| Labels | 949,872 |

The historical load skipped **446 labels** because a required parent record was missing.

These counts describe the verified historical load. Counts may change after additional batches are ingested.

### Verify replay safety

1. Execute `sql/verify_load.sql`.
2. Repeat the same loading command.
3. Execute the verification SQL again.

For an unchanged historical batch, the verified replay produced:
- Zero affected customer rows.
- Zero affected order rows.
- Zero affected label rows.
- No additional duplicate records.

The loader uses upserts, so later batches can update existing records when values change.

## 5. Run model training directly

After creating the prepared dataset and configuring MLflow:

```powershell
python compiled_models.py
```

The compiled trainer runs the team’s six model workflows:

| Team member | Model | Evaluation approach |
|---|---|---|
| Elva | Logistic regression | Stratified holdout with five-fold cross-validation on training data. |
| Elva | Random forest | Chronological holdout. |
| Jonathan | XGBoost | Chronological holdout with whole dates kept together. |
| Jonathan | Logistic regression | Chronological holdout with whole dates kept together. |
| Micole | XGBoost | Stratified holdout. |
| Micole | Random forest | Three-fold stratified cross-validation on development data and an independent test set. |

The workflows use different evaluation sets. Cross-workflow comparisons are descriptive rather than controlled comparisons on one identical test set.

Open the `SP-Buy-Fraud-Detection` experiment in MLflow to inspect the logged results.

## 6. Run the automated Prefect pipeline

### Start the runner

Configure the shared Prefect server address and credentials in `.env`, then run:

```powershell
.\.venv\Scripts\dotenv.exe -f .env run -- .\.venv\Scripts\python.exe -m pipelines.etl_pipeline
```

Keep this process running. It serves the deployment:

```text
automated-data-ingestion/data-ingestion
```

The shared Prefect dashboard schedules and displays runs. The local runner executes the Python code and must remain online. The API address is the HTTPS server base address followed by `/api`, without dashboard paths or query parameters.

After editing the flow, training helpers or `.env`, stop this runner with Ctrl+C and start it again. Refresh the dashboard before opening a new custom run so its parameter form matches the saved code.

### Check deployment availability

In a second terminal, from the repository root:

```powershell
.\.venv\Scripts\dotenv.exe -f .env run -- .\.venv\Scripts\prefect.exe deployment ls
```

Confirm that the deployment is available and shows **Ready** in the dashboard before starting a run.

### Submit a batch

Open the Prefect dashboard:

1. Select **Deployments**.
2. Open **data-ingestion**.
3. Select **Run → Custom run**.
4. Enter:

| Parameter | Value |
|---|---|
| `customers_url` | Public URL of the customers CSV. |
| `orders_url` | Public URL of the orders CSV. |
| `labels_url` | Public URL of the labels CSV. |
| `retrain_elva_logistic_regression` | Retrain Elva’s logistic regression; default `False`. |
| `retrain_elva_random_forest` | Retrain Elva’s random forest; default `False`. |
| `retrain_micole_xgboost` | Retrain Micole’s XGBoost; default `False`. |
| `retrain_micole_random_forest` | Retrain Micole’s random forest; default `False`. |
| `retrain_jonathan_xgboost` | Retrain Jonathan’s XGBoost; default `False`. |
| `retrain_jonathan_logistic_regression` | Retrain Jonathan’s logistic regression; default `False`. |

For the selected champion/challenger pair, enable only `retrain_elva_random_forest` and `retrain_jonathan_xgboost`. Leave the other four model selectors off.

For ingestion only, leave all six selectors off. Enable all six if you want every team model workflow to run. There is no longer a single `retrain` parameter.

Leave **Enforce Parameter Schema** enabled, submit the custom run and monitor its task states and logs. Selecting two models does not guarantee a three-minute runtime; measure the full flow duration, including preparation and training.

### Execution sequence

1. **Extract:** Read the three CSV sources.
2. **Validate:** Check expected columns and reject empty datasets.
3. **Transform:** Apply the shared cleaning rules.
4. **Load:** Upsert cleaned records into RDS and check label relationships.
5. **Log ingestion:** Record database counts, affected rows and skipped labels in an MLflow audit run.
6. **Retrain selected models:** If any model selector is enabled, retrieve the labelled history from RDS, build a temporary training snapshot and launch only those model workflows. Their parameters and metrics are logged to MLflow. If all selectors are off, this stage is skipped.

The training stage creates a temporary dataset from the updated RDS history. It does not rely on the original historical CSV alone.

### Locate outputs

| Output | Location |
|---|---|
| Cleaned customer, order and label records | RDS MySQL |
| Extracted row counts and cleaning audit | Prefect flow logs |
| Before/after database counts and write report | Prefect flow logs |
| Training execution logs | Prefect flow logs |
| Training parameters and metrics | MLflow |
| Comparison summary CSV after retraining | MLflow’s S3-backed artifact storage |
| Fitted model files | Direct training logs these when enabled; ETL currently disables their upload in `pipelines/training.py`. |

Retraining runs receive lineage tags including `etl_run_id`, `dataset_sha256`, `training_rows` and `training_source`.

Use the shared `etl_run_id` to identify model runs belonging to the same pipeline execution.

After the flow completes:
1. Open the `load-...` task logs and review the before/after counts, affected rows and skipped labels.
2. In MLflow, filter the experiment with `tags.etl_run_id = '<PREFECT_FLOW_RUN_ID>'`.
3. Inspect the `ETL_Ingestion_...` audit and the selected model runs, if retraining was enabled. Use evidence from the same flow run throughout the report.

For an unchanged batch, zero affected rows indicate that the replay did not change existing records. Labels missing a customer or order parent are skipped and counted in the audit.

## 7. MLflow deployment and persistence

MLflow runs as a Docker application on AWS Elastic Beanstalk.

The final deployment bundle is:

```text
deploy_mlflow_aws/mlflow-eb-s3-v1.zip
```

The bundle contains the Dockerfile, `persistent_server.py` and `.platform` configuration.

### Implemented storage architecture

- The active MLflow metadata backend is **SQLite**.
- SQLite metadata checkpoints are saved to **S3**.
- The persistence wrapper restores metadata before MLflow starts.
- Model artifacts are stored in **S3**.
- The application uses **one Elastic Beanstalk instance**.

RDS MySQL stores the project’s business data. It is not the implemented MLflow metadata backend.

### Elastic Beanstalk properties

```text
MLFLOW_PERSISTENCE_BUCKET=spbuy-mlflow-grp1-elva-20261126
MLFLOW_PERSISTENCE_PREFIX=mlflow-backups/group1-auto
AWS_DEFAULT_REGION=us-east-1
MLFLOW_ALLOW_EMPTY_START=0
```

First-start initialization was temporarily enabled when creating the initial database and checkpoint. Keep it disabled for the existing deployment.

The S3 bucket retains Block Public Access and server-side encryption. The instance profile needs access to the relevant S3 objects.

### Verified persistence behaviour

The deployment was tested by:
1. Creating an initial metadata checkpoint.
2. Uploading and retrieving a test model.
3. Confirming artifact and checkpoint creation in S3.
4. Disabling first-start initialization.
5. Retrieving the same existing run and model after an Elastic Beanstalk environment update.
6. Verifying the expected model predictions.

Metadata recovery depends on the latest successful checkpoint. The documented test covered an environment update, not full environment termination and recreation.

## 8. Troubleshooting

| Problem | Checks |
|---|---|
| RDS connection fails | Check the endpoint, credentials, lab status, security group and `RDS_SSL_CA` path. |
| Prefect deployment is not Ready | Confirm that the runner process is active and can reach the configured Prefect API. |
| Model selectors are missing or function arguments mismatch after edits | Save the files, restart the flow runner and refresh the custom-run form. The runner does not automatically reload edited modules. |
| Training cannot reach MLflow | Check `MLFLOW_TRACKING_URI` on the training runner and confirm the MLflow environment is healthy. |
| Runs have metrics but no uploaded model | ETL currently forces `LOG_MODEL_ARTIFACTS="0"` in `pipelines/training.py`; direct training uses the runner’s environment setting. |
| A changed `.env` value has no effect | Check for an existing process environment variable and restart the runner. |
| A batch fails during retraining | Check Prefect logs and the related MLflow runs before retrying. Data may already have been loaded into RDS. |
| A repeated batch reports changed rows | Check whether input values changed. Upserts can update existing records. |

