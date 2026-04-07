import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


def evaluer_modele(nom, model, X_train, X_test, y_train, y_test):
    print(f"\n===== {nom} =====")
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))

    if hasattr(model, "predict_proba"):
        print("Probabilités (3 exemples) :")
        print(model.predict_proba(X_test[:3]))

    return model


def main():
    print("Chargement des données...")
    df = pd.read_csv("data/patients_cancer_poumon.csv")

    print("Préparation des données...")
    X = df.drop(columns=[
        "patient_id",
        "image_path",
        "classe_jsrt_source",
        "diagnostic_source",
        "cancer_image",
        "risque_malignite"
    ])
    y = df["risque_malignite"]

    print("Split train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    # 1) Régression logistique
    model_log = LogisticRegression(max_iter=1000)
    model_log = evaluer_modele("Logistic Regression", model_log, X_train, X_test, y_train, y_test)

    # 2) Random Forest
    model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
    model_rf = evaluer_modele("Random Forest", model_rf, X_train, X_test, y_train, y_test)

    # 3) SVM
    model_svm = SVC(probability=True)
    model_svm = evaluer_modele("SVM", model_svm, X_train, X_test, y_train, y_test)

    # On sauvegarde un modèle simple : ici Random Forest
    joblib.dump(model_rf, "models/model_tabulaire.joblib")
    print("\nModèle sauvegardé : Random Forest")


if __name__ == "__main__":
    main()