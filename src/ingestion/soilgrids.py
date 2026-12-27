import rasterio
import json
import math

from pathlib import Path
from pyproj import Transformer
import json
import math

from pathlib import Path
from pyproj import Transformer


# ==========================================
# 1. CONFIGURATION
# ==========================================

CITY = "beni_mellal_test"

LATITUDE = 32.40
LONGITUDE = -6.45

BASE_URL = "https://files.isric.org/soilgrids/latest/data"

OUTPUT_PATH = Path("data/bronze/soilgrids")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. EXTRACTION DES DONNEES DU SOL
# ==========================================

def get_soil_value(property_name, depth, latitude, longitude):

    filename = f"{property_name}_{depth}_mean.vrt"

    url = f"{BASE_URL}/{property_name}/{filename}"

    print(f"Reading: {url}")

    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_TIMEOUT="60"
    ):

        with rasterio.open("/vsicurl/" + url) as src:

            # Transformation des coordonnées GPS
            transformer = Transformer.from_crs(
                "EPSG:4326",
                src.crs,
                always_xy=True
            )

            x, y = transformer.transform(
                longitude,
                latitude
            )

            # Extraction du pixel correspondant
            pixel = next(
                src.sample([(x, y)], masked=True)
            )

            if pixel.mask.any():
                raise ValueError("No soil data for this location")

            value = float(pixel[0])

            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid soil value")

            return value


# ==========================================
# 3. PROGRAMME PRINCIPAL
# ==========================================

def main():

    raw_ph = get_soil_value(
        "phh2o",
        "0-5cm",
        LATITUDE,
        LONGITUDE
    )

    # Conversion de l'unité SoilGrids
    ph = raw_ph / 10

    if not 0 <= ph <= 14:
        raise ValueError("Invalid pH")

    result = {

        "city": CITY,

        "latitude": LATITUDE,

        "longitude": LONGITUDE,

        "depth": "0-5cm",

        "raw_ph": raw_ph,

        "ph": ph,

        "source": "ISRIC SoilGrids"

    }

    print("\n===== SOIL DATA =====")

    print("City:", CITY)

    print("Latitude:", LATITUDE)

    print("Longitude:", LONGITUDE)

    print("Depth: 0-5cm")

    print("Raw pH:", raw_ph)

    print("Soil pH:", ph)


    # Sauvegarde JSON

    file_path = OUTPUT_PATH / f"{CITY}_ph.json"

    with open(file_path, "w", encoding="utf-8") as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nSoil data saved successfully!")

    print(file_path)


if __name__ == "__main__":
    main()
