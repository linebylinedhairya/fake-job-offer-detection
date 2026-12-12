# Methodology notes

1. Load the EMSCAD CSV and identify the binary target.
2. Combine available posting text fields, normalize HTML/whitespace, and discard empty records.
3. Normalize combined text for exact duplicate detection before splitting. Remove repeated records; where identical text has conflicting labels, exclude the conflicting text group.
4. Make a stratified 60/20/20 train/validation/test split (seed 42). TF-IDF is inside each scikit-learn pipeline and is fit on training text only.
5. Compare Logistic Regression, Multinomial Naive Bayes, Random Forest, class-weighted Logistic Regression, and training-only random oversampling with Logistic Regression. Leave validation/test distributions unchanged.
6. Select threshold and saved model using validation fake-class F1. Report test precision, recall, F1, average precision and confusion matrix for each predeclared experiment; explain that comparing many candidates on one test set can still encourage researcher overfitting.

The test set is not used for fitting the vectorizer, fitting a classifier, balancing, or selecting the saved model. For stronger final claims, reserve one final lockbox test after model and threshold decisions.
