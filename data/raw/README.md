# EMSCAD dataset

The raw dataset is intentionally not bundled. Obtain `fake_job_postings.csv` from the Kaggle dataset referenced in the project planning conversation: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction . Confirm access terms and cite the original EMSCAD authors in your report. Place the CSV here. The expected target column is `fraudulent` (0 = real, 1 = fraudulent). The training loader also accepts common variants such as `label` only when values are binary; inspect the source schema before use.
