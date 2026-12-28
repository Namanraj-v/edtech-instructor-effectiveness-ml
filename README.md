# EdTech Instructor Effectiveness Modeling

An end-to-end, leakage-free Machine Learning pipeline to model and predict instructor effectiveness tiers (`Low`, `Medium`, `High`) from 2,000 batch-level records across 120 instructors.

## Key Highlights
* **Data Health & EDA:** Identified severe multicollinearity (`completion_rate` vs. `dropout_rate`, `r = -0.95`), boundary clipping, and a logging anomaly (`completion + dropout > 1.0` in 46.85% of batches).
* **Leakage-Free Target Design:** Constructed a Min-Max scaled composite score purely from learner outcomes and feedback, keeping engagement metrics strictly as leading predictors to avoid circularity.
* **Bayesian Shrinkage:** Applied Empirical Bayes smoothing ($m = 17$ median batches) during batch-to-instructor aggregation to stabilize noisy estimates for instructors with fewer batches.
* **Model Selection (Stratified 5-Fold CV):** Compared Logistic Regression, Random Forest, and Gradient Boosting inside scikit-learn `Pipeline`s. Regularized **Logistic Regression** generalized best (**74.2% CV Accuracy**, **0.726 Macro F1**, zero `Low`→`High` misclassifications), while tree ensembles overfit on `n = 120`.
* **Actionable Insights:** Active learner participation (`feedback_response_rate`, `forum_activity_rate`, `assignment_submission_rate`) proved 2–3x more predictive than passive `avg_watch_time` or `batch_count`.

## Tech Stack
`Python` | `Pandas` | `NumPy` | `Scikit-Learn` | `Matplotlib` | `Seaborn`
