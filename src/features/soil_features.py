import pandas as pd
import numpy as np
import logging

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

SILVER_PATH = Path("data/silver/soilgrids")

GOLD_PATH = Path("data/gold/soil")

GOLD_PATH.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. POIDS DES PROFONDEURS
# ==========================================

DEPTH_WEIGHTS = {

    "0-5cm": 5,

    "5-15cm": 10,

    "15-30cm": 15

}


# ==========================================
# 3. VARIABLES DU SOL
# ==========================================

SOIL_COLUMNS = [

    "nitrogen",
    "clay",
    "sand",
    "silt",
    "organic_carbon"

]


# ==========================================
# 4. CHARGEMENT DES DONNEES
# ==========================================

def load_soil_data():

    files = sorted(
        SILVER_PATH.glob("*_soil.parquet")
    )

    if not files:

        raise FileNotFoundError(
            "No soil Parquet files found"
        )

    all_data = []

    for file in files:

        logging.info(f"Loading {file.name}")

        df = pd.read_parquet(file)

        all_data.append(df)

    soil = pd.concat(

        all_data,

        ignore_index=True

    )

    return soil


# ==========================================
# 5. VALIDATION DES DONNEES
# ==========================================

def validate_soil_data(df):

    required_columns = [

        "city",
        "latitude",
        "longitude",
        "depth",
        "ph",
        "nitrogen",
        "clay",
        "sand",
        "silt",
        "organic_carbon"

    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Missing column: {column}"
            )

    if df[required_columns].isnull().any().any():

        print(df[required_columns].isnull().sum())

        raise ValueError(
            "Missing soil values detected"
        )

    if df.duplicated(
        ["latitude", "longitude", "depth"]
    ).any():

        raise ValueError(
            "Duplicate soil observations"
        )

    if not np.isfinite(
        df[SOIL_COLUMNS + ["ph"]].to_numpy(dtype=float)
    ).all():

        raise ValueError("Invalid numerical values")

    if not df["ph"].between(0, 14).all():

        raise ValueError("Invalid pH")

    for column in ["clay", "sand", "silt"]:

        if not df[column].between(0, 100).all():

            raise ValueError(
                f"Invalid percentage: {column}"
            )

    for column in ["nitrogen", "organic_carbon"]:

        if (df[column] < 0).any():

            raise ValueError(
                f"Negative value: {column}"
            )

    texture = (

        df["clay"] +

        df["sand"] +

        df["silt"]

    )

    if not texture.between(99, 101).all():

        raise ValueError(
            "Verify soil texture percentages"
        )

    logging.info("Soil validation completed")


# ==========================================
# 6. MOYENNE PONDEREE
# ==========================================

def weighted_average(values, weights):

    result = np.average(

        values,

        weights=weights

    )

    return result


# ==========================================
# 7. FEATURE ENGINEERING
# ==========================================

def create_soil_features(df):

    results = []

    groups = df.groupby(

        ["city", "latitude", "longitude"]

    )

    for (city, latitude, longitude), group in groups:

        logging.info(f"Processing {city}")

        group = group.copy()

        # Vérifier les trois profondeurs

        if set(group["depth"]) != set(DEPTH_WEIGHTS):

            raise ValueError(
                f"Incomplete soil depths for {city}"
            )

        # Ajouter les poids

        group["weight"] = group["depth"].map(
            DEPTH_WEIGHTS
        )

        # Créer une ligne par localisation

        row = {

            "city": city,

            "latitude": latitude,

            "longitude": longitude

        }

        # Calcul des moyennes pondérées

        for column in SOIL_COLUMNS:

            row[f"{column}_0_30cm"] = weighted_average(

                group[column],

                group["weight"]

            )

        # Conserver le pH de chaque profondeur

        ph_values = group.set_index("depth")["ph"]

        row["ph_0_5cm"] = ph_values["0-5cm"]

        row["ph_5_15cm"] = ph_values["5-15cm"]

        row["ph_15_30cm"] = ph_values["15-30cm"]

        # Variation du pH selon la profondeur

        row["ph_range"] = (

            group["ph"].max() -

            group["ph"].min()

        )

        # Somme des textures

        row["texture_total"] = (

            row["clay_0_30cm"] +

            row["sand_0_30cm"] +

            row["silt_0_30cm"]

        )

        # Fraction dominante

        textures = {

            "Clay": row["clay_0_30cm"],

            "Sand": row["sand_0_30cm"],

            "Silt": row["silt_0_30cm"]

        }

        row["dominant_fraction"] = max(

            textures,

            key=textures.get

        )

        results.append(row)

    final_df = pd.DataFrame(results)

    return final_df


# ==========================================
# 8. CONTROLE QUALITE GOLD
# ==========================================

def quality_report(df):

    print("\n===== SOIL QUALITY REPORT =====")

    print("Shape:", df.shape)

    print("Locations:", len(df))

    print(
        "Missing values:",
        df.isnull().sum().sum()
    )

    print(
        "Duplicates:",
        df.duplicated(
            ["latitude", "longitude"]
        ).sum()
    )

    print("\n===== TEXTURE VERIFICATION =====")

    print(

        df[

            [
                "city",
                "clay_0_30cm",
                "sand_0_30cm",
                "silt_0_30cm",
                "texture_total"
            ]

        ].round(3).to_string(index=False)

    )


# ==========================================
# 9. SAUVEGARDE GOLD
# ==========================================

def save_gold_data(df):

    parquet_path = GOLD_PATH / "soil_features.parquet"

    csv_path = GOLD_PATH / "soil_features.csv"

    df.to_parquet(

        parquet_path,

        index=False

    )

    df.to_csv(

        csv_path,

        index=False,

        sep=";",

        encoding="utf-8-sig"

    )

    logging.info(f"Saved {parquet_path}")

    logging.info(f"Saved {csv_path}")


# ==========================================
# 10. PROGRAMME PRINCIPAL
# ==========================================

def main():

    logging.info(
        "Starting Soil Feature Engineering"
    )

    # Charger les données Silver

    soil = load_soil_data()

    print("\n===== SILVER DATA =====")

    print(soil.to_string(index=False))

    # Valider les données

    validate_soil_data(soil)

    # Créer les nouvelles variables

    features = create_soil_features(soil)

    # Contrôle qualité

    quality_report(features)

    # Sauvegarder les résultats

    save_gold_data(features)

    print("\n===== GOLD SOIL DATASET =====")

    print(

        features.round(4).to_string(index=False)

    )

    print("\n===================================")

    print("      AGRIINTEL SOIL REPORT")

    print("===================================")

    print("Silver rows:", len(soil))

    print("Gold rows:", len(features))

    print("Features:", len(features.columns))

    print("Locations:", len(features))

    print("Missing values:", features.isnull().sum().sum())

    print("===================================")

    print("Soil Feature Engineering completed")


if __name__ == "__main__":

    main()
