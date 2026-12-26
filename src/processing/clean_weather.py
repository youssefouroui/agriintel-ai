import pandas as pd
import json
from pathlib import Path

# 1. Chemin du fichier JSON
file_path = Path(
    "data/bronze/nasa_power/beni_mellal_20250101_20250107.json"
)

# 2. Lire le fichier JSON
with open(file_path, "r", encoding="utf-8") as file:
    data = json.load(file)

# 3. Extraire les données météo
weather = data["properties"]["parameter"]

# 4. Créer un DataFrame
df = pd.DataFrame(weather)

# 5. Transformer l'index en colonne
df = df.reset_index()

# 6. Renommer les colonnes
df = df.rename(columns={
    "index": "date",
    "T2M": "temperature",
    "RH2M": "humidity",
    "PRECTOTCORR": "precipitation"
})

# 7. Convertir la date
df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")

# 8. Ajouter les informations géographiques
df["city"] = "Beni Mellal"
df["latitude"] = 32.34
df["longitude"] = -6.36

# 9. Afficher le résultat
print(df)
# Afficher les 5 premières lignes
print(df.head())

# Afficher les types des colonnes
df.info()

# Statistiques descriptives
print(df.describe())

# Détecter les valeurs manquantes
print(df.isnull().sum())

# Détecter les doublons
print(df.duplicated().sum())

# Dimensions du tableau
print(df.shape)
# Colonnes météorologiques
columns = ["temperature", "humidity", "precipitation"]

# Remplacer les valeurs manquantes codées par NASA
fill_value = data["header"]["fill_value"]

df[columns] = df[columns].replace(fill_value, float("nan"))

# Supprimer les lignes identiques
df = df.drop_duplicates()

# Vérifier les valeurs météorologiques
df.loc[~df["humidity"].between(0, 100), "humidity"] = float("nan")

df.loc[df["precipitation"] < 0, "precipitation"] = float("nan")

# Trier les données par date
df = df.sort_values("date")

# Réinitialiser les index
df = df.reset_index(drop=True)

# Vérification finale
print("===== DATA QUALITY REPORT =====")

print("Missing values:")
print(df.isnull().sum())

print("Duplicates:", df.duplicated().sum())

print("Shape:", df.shape)

print(df)
# Créer le dossier Silver
silver_folder = Path("data/silver/weather")

silver_folder.mkdir(parents=True, exist_ok=True)

# Définir le fichier
output_path = silver_folder / "beni_mellal_20250101_20250107.parquet"

# Sauvegarder les données
df.to_parquet(output_path, index=False)

print("Silver data saved successfully!")
import pandas as pd
import json
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

BRONZE_PATH = Path("data/bronze/nasa_power")
SILVER_PATH = Path("data/silver/weather")


# 1. Lire et transformer un fichier JSON
def process_file(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    weather = data["properties"]["parameter"]

    df = pd.DataFrame(weather)

    df = df.reset_index()

    df = df.rename(columns={
        "index": "date",
        "T2M": "temperature",
        "RH2M": "humidity",
        "PRECTOTCORR": "precipitation"
    })

    df["date"] = pd.to_datetime(
        df["date"], format="%Y%m%d"
    )

    # Extraire le nom de la ville
    city = file_path.stem.rsplit("_", 2)[0]

    df["city"] = city

    # Extraire les coordonnées du JSON
    coordinates = data["geometry"]["coordinates"]

    df["longitude"] = coordinates[0]
    df["latitude"] = coordinates[1]

    # Remplacer les valeurs manquantes
    columns = ["temperature", "humidity", "precipitation"]

    fill_value = data["header"]["fill_value"]

    df[columns] = df[columns].replace(
        fill_value, float("nan")
    )

    return df


# 2. Nettoyer les données
def clean_data(df):

    df = df.drop_duplicates().copy()

    df.loc[
        ~df["humidity"].between(0, 100),
        "humidity"
    ] = float("nan")

    df.loc[
        df["precipitation"] < 0,
        "precipitation"
    ] = float("nan")

    df = df.sort_values(["city", "date"])

    df = df.reset_index(drop=True)

    return df


# 3. Programme principal
def main():

    files = sorted(
        BRONZE_PATH.glob("*_20250101_20250131.json")
    )

    logging.info(f"Files found: {len(files)}")

    if not files:
        raise FileNotFoundError("No JSON files found")

    all_data = []

    for file_path in files:

        logging.info(f"Processing {file_path.name}")

        df = process_file(file_path)

        all_data.append(df)

    # Fusionner tous les DataFrames
    final_df = pd.concat(all_data, ignore_index=True)

    # Nettoyer les données
    final_df = clean_data(final_df)

    # Contrôle qualité
    print("\n===== DATA QUALITY REPORT =====")

    print("Shape:", final_df.shape)

    print("Cities:", final_df["city"].nunique())

    print("\nMissing values:")
    print(final_df.isnull().sum())

    print("\nRows per city:")
    print(final_df.groupby("city").size())

    print("\nDuplicates:")
    print(final_df.duplicated(["city", "date"]).sum())

    print("\nFirst 10 rows:")
    print(final_df.head(10))

    # Sauvegarder le résultat
    SILVER_PATH.mkdir(parents=True, exist_ok=True)

    output = SILVER_PATH / "morocco_weather_202501.parquet"

    final_df.to_parquet(output, index=False)

    logging.info("Silver dataset saved successfully")


if __name__ == "__main__":
    main()
