import os
import pandas as pd
import numpy as np
from PIL import Image
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Concatenate


IMG_SIZE = (128, 128)


def charger_image(path):
    img = Image.open(path).convert("L")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=-1)
    return img_array


def creer_dataset_multimodal(df):
    X_img = []
    X_tab = []
    y = []

    for _, row in df.iterrows():
        image_path = row["image_path"]

        if not os.path.exists(image_path):
            print(f"Image introuvable : {image_path}")
            continue

        try:
            img = charger_image(image_path)
            X_img.append(img)

            X_tab.append([
                row["proba_risque_0"],
                row["proba_risque_1"],
                row["proba_risque_2"]
            ])

            y.append(row["cancer_image"])

        except Exception as e:
            print(f"Erreur avec {image_path} : {e}")

    return np.array(X_img), np.array(X_tab), np.array(y)


def construire_modele_multimodal():
    # Branche image
    image_input = Input(shape=(128, 128, 1), name="image_input")
    x = Conv2D(32, (3, 3), activation="relu")(image_input)
    x = MaxPooling2D((2, 2))(x)
    x = Conv2D(64, (3, 3), activation="relu")(x)
    x = MaxPooling2D((2, 2))(x)
    x = Conv2D(128, (3, 3), activation="relu")(x)
    x = MaxPooling2D((2, 2))(x)
    x = Flatten()(x)
    x = Dense(64, activation="relu")(x)

    # Branche tabulaire
    tab_input = Input(shape=(3,), name="tab_input")
    t = Dense(16, activation="relu")(tab_input)

    # Fusion
    combined = Concatenate()([x, t])
    z = Dense(32, activation="relu")(combined)
    z = Dropout(0.3)(z)
    output = Dense(1, activation="sigmoid")(z)

    model = Model(inputs=[image_input, tab_input], outputs=output)

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def tracer_courbes(history):
    import matplotlib.pyplot as plt

    os.makedirs("outputs/figures", exist_ok=True)

    plt.figure()
    plt.plot(history.history["accuracy"], label="train_accuracy")
    plt.plot(history.history["val_accuracy"], label="val_accuracy")
    plt.title("Accuracy - modèle multimodal")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/figures/multimodal_accuracy.png")
    plt.show()

    plt.figure()
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.title("Loss - modèle multimodal")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/figures/multimodal_loss.png")
    plt.show()


def main():
    print("Chargement des données...")
    df = pd.read_csv("data/patients_cancer_poumon.csv")

    print("Chargement du modèle tabulaire...")
    tab_model = joblib.load("models/model_tabulaire.joblib")

    df["image_path"] = df["image_path"].astype(str).str.replace("\\", "/", regex=False)

    print("Préparation des données tabulaires pour les probabilités...")
    X_tabulaire = df.drop(columns=[
        "patient_id",
        "image_path",
        "classe_jsrt_source",
        "diagnostic_source",
        "cancer_image",
        "risque_malignite"
    ])

    probas = tab_model.predict_proba(X_tabulaire)

    df["proba_risque_0"] = probas[:, 0]
    df["proba_risque_1"] = probas[:, 1]
    df["proba_risque_2"] = probas[:, 2]

    print("Séparation train / test...")
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["cancer_image"]
    )

    print("Séparation train / validation...")
    train_df, val_df = train_test_split(
        train_df,
        test_size=0.2,
        random_state=42,
        stratify=train_df["cancer_image"]
    )

    print("Création des datasets multimodaux...")
    X_train_img, X_train_tab, y_train = creer_dataset_multimodal(train_df)
    X_val_img, X_val_tab, y_val = creer_dataset_multimodal(val_df)
    X_test_img, X_test_tab, y_test = creer_dataset_multimodal(test_df)

    print("Taille X_train_img :", X_train_img.shape)
    print("Taille X_train_tab :", X_train_tab.shape)
    print("Taille X_test_img  :", X_test_img.shape)
    print("Taille X_test_tab  :", X_test_tab.shape)

    print("Construction du modèle multimodal...")
    model = construire_modele_multimodal()
    model.summary()

    print("Entraînement du modèle multimodal...")
    history = model.fit(
        [X_train_img, X_train_tab], y_train,
        validation_data=([X_val_img, X_val_tab], y_val),
        epochs=10,
        batch_size=16
    )

    print("Évaluation sur le test...")
    y_pred_proba = model.predict([X_test_img, X_test_tab])
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()

    acc = accuracy_score(y_test, y_pred)
    print("Accuracy :", acc)
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))

    print("Sauvegarde du modèle...")
    os.makedirs("models", exist_ok=True)
    model.save("models/multimodal_model.keras")

    print("Création des courbes...")
    tracer_courbes(history)

    print("Modèle multimodal sauvegardé avec succès !")


if __name__ == "__main__":
    main()