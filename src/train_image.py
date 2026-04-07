import os
import pandas as pd
import numpy as np
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

import tensorflow as tf
from tensorflow.keras import layers, models


IMG_SIZE = (128, 128)


def charger_image(path):
    img = Image.open(path).convert("L")   # niveau de gris
    img = img.resize(IMG_SIZE)            # redimensionner
    img_array = np.array(img) / 255.0     # normaliser entre 0 et 1
    img_array = np.expand_dims(img_array, axis=-1)  # ajouter canal
    return img_array


def creer_dataset(df):
    X = []
    y = []

    for _, row in df.iterrows():
        image_path = row["image_path"]
        label = row["cancer_image"]

        if not os.path.exists(image_path):
            print(f"Image introuvable : {image_path}")
            continue

        try:
            img = charger_image(image_path)
            X.append(img)
            y.append(label)
        except Exception as e:
            print(f"Erreur avec {image_path} : {e}")

    return np.array(X), np.array(y)


def construire_modele():
    model = models.Sequential([
        layers.Input(shape=(128, 128, 1)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid")
    ])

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
    plt.title("Accuracy - modèle image seul")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/figures/image_accuracy.png")
    plt.show()

    plt.figure()
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.title("Loss - modèle image seul")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/figures/image_loss.png")
    plt.show()


def main():
    print("Chargement du CSV...")
    df = pd.read_csv("data/patients_cancer_poumon.csv")

    print("Aperçu des colonnes utiles...")
    print(df[["image_path", "cancer_image"]].head())

    # correction simple des chemins Windows -> slash normal
    df["image_path"] = df["image_path"].astype(str).str.replace("\\", "/", regex=False)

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

    print("Création des datasets image...")
    X_train, y_train = creer_dataset(train_df)
    X_val, y_val = creer_dataset(val_df)
    X_test, y_test = creer_dataset(test_df)

    print("Taille X_train :", X_train.shape)
    print("Taille X_val   :", X_val.shape)
    print("Taille X_test  :", X_test.shape)

    print("Construction du modèle CNN...")
    model = construire_modele()
    model.summary()

    print("Entraînement du modèle...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=10,
        batch_size=16
    )

    print("Évaluation sur le test...")
    y_pred_proba = model.predict(X_test)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()

    acc = accuracy_score(y_test, y_pred)
    print("Accuracy :", acc)
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))

    print("Sauvegarde du modèle...")
    os.makedirs("models", exist_ok=True)
    model.save("models/image_only_model.keras")

    print("Création des courbes...")
    tracer_courbes(history)

    print("Modèle image sauvegardé avec succès !")


if __name__ == "__main__":
    main()