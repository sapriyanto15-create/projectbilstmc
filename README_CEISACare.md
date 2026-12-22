# CEISACare Research Replication Guide

**Research title:** *Public Service Ticket Priority Classification for CEISACare Using Bi-LSTM and FastText with Entity Data Masking*  
**Primary notebook:** `Final_Bilstm_Ceisacare.ipynb`

## 1. Purpose and scope

This repository documents a reproducible workflow for classifying CEISACare service tickets into three priority classes: **Low**, **Medium**, and **High**. The notebook contains data inspection, text masking and preprocessing, rule-based label generation, grouped and stratified data splitting, FastText embeddings, three Bi-LSTM model configurations with attention, conventional machine-learning baselines, model evaluation, error analysis, efficiency measurement, paired statistical analysis, ablation comparison, and artifact packaging.

This guide describes the workflow implemented in the notebook. It does not guarantee that a new run will reproduce identical scores: results may vary with the input data, package versions, hardware, and runtime behavior.

## 2. Repository contents and input data

Required notebook:

- `Final_Bilstm_Ceisacare.ipynb` — the experiment pipeline (Steps 01–20).

Expected source CSV fields include:

- `NOMOR TIKET`
- `URAIAN TIKET`
- `KATEGORI TIKET`
- `WAKTU REKAM`

The ticket description field, `URAIAN TIKET`, is required for text processing. The notebook reads fields as strings to avoid changing ticket identifiers or codes. Step 02 supports a CSV upload in Google Colab; for a local Jupyter environment, update `CSV_PATH` in that step. Check the file's encoding and delimiter if loading fails.

**Data protection:** The source ticket data may contain confidential or identifying information. Obtain authorization before using it, apply the notebook's masking process, and do not publish raw tickets, identifiers, credentials, company names, model artifacts containing sensitive information, or derived files that could reveal protected data. The dataset is not included in this documentation package.

## 3. Environment and dependencies

The notebook is designed for Python 3 and can be run in Google Colab or a compatible Jupyter environment. Its imports and processing steps use the following main packages:

- NumPy and Pandas
- Matplotlib and Seaborn
- scikit-learn
- TensorFlow / Keras
- Gensim (FastText)
- XGBoost
- Joblib

Example installation command (package versions are not pinned by the notebook):

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn tensorflow gensim xgboost joblib
```

Some notebook cells install or validate dependencies at runtime. Use an isolated environment and confirm package compatibility before executing the full notebook. For a traceable replication, record the actual environment after installation:

```bash
python --version
python -m pip freeze > requirements-lock.txt
```

Also record the operating system, runtime type, CPU/GPU model, available memory, and CUDA/cuDNN versions when applicable. The notebook sets the random seed to `42`, but a fixed seed alone does not guarantee bit-for-bit determinism across hardware and library versions.

## 4. Execution procedure

1. Open `Final_Bilstm_Ceisacare.ipynb` in Google Colab or Jupyter.
2. Provide an authorized source CSV. In local Jupyter, edit `CSV_PATH` in Step 02.
3. Run the notebook cells in order, from Step 01 through Step 20. Do not skip supporting diagnostic or audit cells: later steps load artifacts and variables created earlier.
4. Check each step's output and confirm that the expected files exist before proceeding.
5. Keep the generated output folders intact until Step 20 has completed packaging.
6. Save the notebook, environment details, logs, and final artifact archive for the replication record.

The notebook uses `/content/...` paths, which are appropriate for Google Colab. When running locally, update these paths consistently to locations available on the local machine.

## 5. Workflow map

| Step | Purpose | Key notes |
|---|---|---|
| 01 | Import libraries and configure the run | Sets seed `42`; label order is Low, Medium, High. |
| 02 | Load the source CSV | Colab upload or local `CSV_PATH`. |
| 03 | Data-quality audit | Checks missing values and duplicates; repeated descriptions and ticket IDs are audited rather than automatically treated as identical records. |
| 04 | Exploratory data analysis | `KATEGORI TIKET` is descriptive only. |
| 05 | Typed entity masking | Normalizes HTML and masks entities in ticket descriptions. |
| 06 | Text cleaning | Creates `DESKRIPSI_CLEAN`; removes descriptions that become empty. |
| 07 | Rule-based priority labeling | Creates `PRIORITY_LABEL`, `RULE_REASON`, `RULE_CONFIDENCE`, `NEEDS_REVIEW`, and `MATCHED_INDICATOR`. |
| 08 | Label validation and data split | Uses grouped stratified splitting; target proportions are 80% train, 10% validation, and 10% test. |
| 09 | Tokenization and FastText | Trains Skip-Gram FastText embeddings from training text; embedding dimension is 300. |
| 10 | Bi-LSTM experiments | Trains three Bi-LSTM + FastText + attention configurations, referred to here as **BiLSTM A**, **BiLSTM B**, and **BiLSTM C**. |
| 11 | Machine-learning baselines | Logistic Regression, Multinomial Naive Bayes, and Linear SVM use TF-IDF; XGBoost uses TF-IDF with TruncatedSVD. |
| 12 | Final model comparison | Selects models using validation Macro-F1; the test set is reserved for final evaluation. |
| 13 | Error analysis | Produces confusion matrices and prediction-error summaries for validation and test predictions. |
| 14 | Model efficiency evaluation | Measures inference time, throughput, model file size, and neural-model parameter counts. Historical training times are not reconstructed as a uniform comparison. |
| 15 | Paired statistical evaluation | Uses paired bootstrap resampling on saved test predictions to estimate 95% confidence intervals for Macro-F1 and paired differences. This is not a substitute for multi-seed retraining. |
| 16 | Bi-LSTM ablation/configuration comparison | Compares saved Bi-LSTM configurations and results; it does not retrain the models. |
| 17 | Final result tables and plots | Consolidates validation and test metrics and creates comparison figures. |
| 18 | Results and discussion support | Generates an initial narrative and threats-to-validity material from the actual Step 17 results; researchers must review and develop it. |
| 19 | Reproducibility and consistency audit | Checks expected artifacts, split sizes, prediction counts, label order, and metric consistency. |
| 20 | Artifact packaging | Collects available Step 08–19 outputs into an archive and records missing folders. |

## 6. Methodological safeguards

- **Label provenance:** `PRIORITY_LABEL` is generated by rules (weak/rule-derived labels). It must not be described as independently verified ground truth unless a separate human-annotation and adjudication process has been completed.
- **Category exclusion:** `KATEGORI TIKET` is used for descriptive EDA only. It is not a label-generation input and is not a model feature.
- **Group separation:** The split groups related records to reduce leakage across train, validation, and test partitions. Preserve the generated split files when comparing models.
- **Training-only representation learning:** FastText is trained using the training corpus in Step 09. Do not fit text representations using validation or test text if the goal is to preserve the intended experimental protocol.
- **Model selection:** Use validation metrics, particularly Macro-F1 as implemented in the notebook, to select a model. Do not use test results to tune hyperparameters or choose the winning configuration.
- **Masking limitations:** Regex/entity masking may miss unseen patterns or mask legitimate content. Inspect masking samples and document manual quality checks without exposing sensitive examples.
- **Statistical interpretation:** Paired bootstrap intervals quantify uncertainty conditional on the saved test predictions. They do not capture variability from retraining with different random seeds.

## 7. Outputs and artifact handling

The notebook writes intermediate and final artifacts under `/content/CEISACare_StepXX_Output` directories. Exact filenames are defined in the relevant notebook cells. Important outputs include processed data, split CSV files, tokenized sequences, tokenizer and embedding artifacts, trained models, predictions, evaluation tables, plots, audit reports, and a final ZIP archive.

Do not assume an output exists merely because a step is described. Confirm the files produced by the current run. Step 20 packages available output folders and reports folders that were not found; therefore, inspect its log and the archive contents after packaging.

## 8. Replication checklist

- [ ] Authorized and appropriately de-identified input data obtained.
- [ ] Source data schema, row count, encoding, delimiter, and date range recorded.
- [ ] Python and package versions recorded (`requirements-lock.txt`).
- [ ] Runtime and hardware details recorded.
- [ ] Notebook executed sequentially from Step 01 to Step 20.
- [ ] Label-generation rules and any manual review documented.
- [ ] Grouped train/validation/test split artifacts preserved.
- [ ] Validation-based model selection followed; test set used only for final evaluation.
- [ ] All metrics, plots, logs, and model artifacts checked.
- [ ] Reproducibility audit reviewed and any failed checks explained.
- [ ] Final archive inspected for completeness and sensitive information.

## 9. Reporting recommendations

When publishing or sharing a replication, report the dataset version and access conditions, preprocessing and masking rules, label-generation procedure, split strategy, random seed, package versions, hardware, model configurations, validation-based selection procedure, test metrics, and limitations. Clearly distinguish results reproduced by the new researcher from results previously reported by the original experiment. Do not invent missing runtime details or claim exact reproducibility without evidence.

## 10. Contact and provenance

Use the notebook as the authoritative implementation of the pipeline. If this guide and the notebook appear inconsistent, inspect the relevant code cell and record the discrepancy rather than silently changing the experiment. Any modification to labeling, splitting, preprocessing, or model configuration should be documented as a deviation from the reference workflow.
