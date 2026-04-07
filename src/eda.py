
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from config import FIGURES_DIR, METRICS_DIR
from utils import load_dataframe, resolve_image_path

def main() -> None:
    df = load_dataframe()

    print("=" * 80)
    print("APERÇU")
    print(df.head())
    print("=" * 80)
    print("SHAPE:", df.shape)
    print("=" * 80)
    print(df.info())
    print("=" * 80)
    print("Valeurs manquantes:")
    print(df.isna().sum())

    summary = {
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "missing_values": df.isna().sum().to_dict(),
        "target_distribution_risque_malignite": df["risque_malignite"].value_counts().sort_index().to_dict(),
        "target_distribution_cancer_image": df["cancer_image"].value_counts().sort_index().to_dict(),
        "classe_jsrt_source": df["classe_jsrt_source"].value_counts().to_dict(),
        "numeric_describe": df.describe().to_dict(),
    }
    (METRICS_DIR / "eda_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Figure 1
    plt.figure(figsize=(6, 4))
    df["risque_malignite"].value_counts().sort_index().plot(kind="bar")
    plt.title("Répartition du risque de malignité")
    plt.xlabel("Classe")
    plt.ylabel("Nombre d'exemples")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_risque_malignite_distribution.png", dpi=200)
    plt.close()

    # Figure 2
    plt.figure(figsize=(6, 4))
    df["age"].hist(bins=20)
    plt.title("Distribution de l'âge")
    plt.xlabel("Âge")
    plt.ylabel("Fréquence")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_age_distribution.png", dpi=200)
    plt.close()

    # Figure 3
    plt.figure(figsize=(6, 4))
    plt.scatter(df["tabagisme_paquets_annee"], df["age"], alpha=0.7)
    plt.title("Âge vs tabagisme")
    plt.xlabel("Tabagisme (paquets-années)")
    plt.ylabel("Âge")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_age_vs_tabagisme.png", dpi=200)
    plt.close()

    # Figure 4
    num_cols = df.select_dtypes(include=np.number).columns
    corr = df[num_cols].corr()
    plt.figure(figsize=(12, 8))
    plt.imshow(corr, aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(num_cols)), num_cols, rotation=90)
    plt.yticks(range(len(num_cols)), num_cols)
    plt.title("Matrice de corrélation")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_correlation_matrix.png", dpi=200)
    plt.close()

    # Representative images
    classes = ["sain", "benin", "malin"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, cls in enumerate(classes):
        row = df[df["classe_jsrt_source"] == cls].iloc[0]
        img_path = resolve_image_path(row["image_path"])
        img = Image.open(img_path).convert("L")
        axes[i].imshow(img, cmap="gray")
        axes[i].set_title(cls)
        axes[i].axis("off")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_sample_xrays.png", dpi=200)
    plt.close()

    print("EDA terminée. Figures et résumé enregistrés dans outputs/")

if __name__ == "__main__":
    main()
