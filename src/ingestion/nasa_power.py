import requests
import time
import json
from pathlib import Path

url = "https://power.larc.nasa.gov/api/temporal/daily/point"

params = {
    "latitude": 32.34,
    "longitude": -6.36,
    "start": "20250101",
    "end": "20250107",
    "community": "AG",
    "parameters": "T2M,RH2M,PRECTOTCORR",
    "format": "JSON"
}

response = requests.get(url, params=params, timeout=60)

response.raise_for_status()

data = response.json()
# Créer le dossier de stockage
folder = Path("data/bronze/nasa_power")

folder.mkdir(parents=True, exist_ok=True)

# Définir le nom du fichier
file_path = folder / "beni_mellal_20250101_20250107.json"

# Sauvegarder les données brutes
with open(file_path, "w", encoding="utf-8") as file:
    json.dump(data, file, indent=4, ensure_ascii=False)

print("Données sauvegardées avec succès !")
print(file_path)

weather = data["properties"]["parameter"]

temperature = weather["T2M"]
humidity = weather["RH2M"]
precipitation = weather["PRECTOTCORR"]

records = []

for date in temperature:

    record = {
        "date": date,
        "city": "Beni Mellal",
        "latitude": 32.34,
        "longitude": -6.36,
        "temperature": temperature[date],
        "humidity": humidity[date],
        "precipitation": precipitation[date]
    }

    records.append(record)

for record in records:
    print(record)
import requests
import json
import logging
from pathlib import Path

# Configuration des logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Configuration de l'API
URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


# Fonction 1 : collecter les données
def fetch_weather_data(latitude, longitude, start, end):

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start": start,
        "end": end,
        "community": "AG",
        "parameters": "T2M,RH2M,PRECTOTCORR",
        "format": "JSON"
    }

    logging.info("Fetching weather data...")

    response = requests.get(URL, params=params, timeout=60)

    response.raise_for_status()

    data = response.json()

    if not data.get("properties", {}).get("parameter"):
        raise ValueError("Invalid weather data")

    logging.info("Data fetched successfully")

    return data


# Fonction 2 : sauvegarder les données
def save_raw_data(data, city, start, end):

    folder = Path("data/bronze/nasa_power")

    folder.mkdir(parents=True, exist_ok=True)

    filename = f"{city}_{start}_{end}.json"

    file_path = folder / filename

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    logging.info(f"Data saved in {file_path}")


# Fonction principale
def main():

    city = "beni_mellal"
    latitude = 32.34
    longitude = -6.36

    start = "20250101"
    end = "20250107"

    try:

        data = fetch_weather_data(
            latitude,
            longitude,
            start,
            end
        )

        save_raw_data(data, city, start, end)

    except requests.exceptions.RequestException as error:
        logging.error(f"API error: {error}")
        raise

    except (ValueError, OSError) as error:
        logging.error(f"Data or file error: {error}")
        raise


if __name__ == "__main__":
    main()
def main():

    cities = {
        "beni_mellal": (32.34, -6.36),
        "agadir": (30.42, -9.60),
        "marrakech": (31.63, -8.00),
        "casablanca": (33.57, -7.59),
        "rabat": (34.02, -6.84),
        "fes": (34.03, -5.00),
        "meknes": (33.89, -5.55),
        "tanger": (35.76, -5.83),
        "oujda": (34.68, -1.91),
        "errachidia": (31.93, -4.42)
    }

    start = "20250101"
    end = "20250131"

    success = 0
    failed = []

    for city, (latitude, longitude) in cities.items():

        logging.info(f"Processing {city}")

        try:

            data = fetch_weather_data(
                latitude,
                longitude,
                start,
                end
            )

            save_raw_data(data, city, start, end)

            success += 1

        except (requests.exceptions.RequestException,
                ValueError, OSError) as error:

            logging.error(f"Error in {city}: {error}")

            failed.append(city)

        time.sleep(2)

    logging.info("======== REPORT ========")
    logging.info(f"Total cities: {len(cities)}")
    logging.info(f"Success: {success}")
    logging.info(f"Failed: {len(failed)}")
    logging.info(f"Failed cities: {failed}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
