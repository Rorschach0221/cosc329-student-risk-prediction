from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline


def get_models(seed=42):
    classifiers = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=seed,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=seed
        ),

        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            cache_size=512
        ),

        "Naive Bayes": GaussianNB()
    }

    models = {}

    for name, classifier in classifiers.items():
        models[name] = Pipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=seed)),
            ("classifier", classifier)
        ])

    return models


if __name__ == "__main__":
    models = get_models()

    for name, model in models.items():
        print(name)
        print(model)
        print()

    print("All models initialized successfully.")