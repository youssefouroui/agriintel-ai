import pandas as pd
import folium

from pathlib import Path

# Charger les données

file_path = Path(
    "data/silver/soilgrids/multi/morocco_soil.parquet"
)

df = pd.read_parquet(file_path)

# Créer une carte centrée sur le Maroc

morocco_map = folium.Map(
    location=[31.79, -7.09],
    zoom_start=6,
    tiles="OpenStreetMap"
)

# Regrouper les données par localisation

locations = df.groupby(
    ["city", "latitude", "longitude"]
)

# Parcourir les localisations

for (city, latitude, longitude), group in locations:

    complete_depths = int(group["complete"].sum())

    if complete_depths == 3:

        color = "green"
        status = "Complete"

    else:

        color = "red"
        status = "Incomplete"

    # Informations affichées au clic

    popup = f"""
    <h3>{city}</h3>

    <b>Latitude:</b> {latitude}<br>
    <b>Longitude:</b> {longitude}<br>
    <b>Status:</b> {status}<br>
    <b>Complete depths:</b> {complete_depths}/3<br>
    """

    for _, row in group.iterrows():

        ph = row["ph"]

        if pd.isna(ph):
            ph = "No Data"

        popup += f"""
        <hr>
        <b>Depth:</b> {row["depth"]}<br>
        <b>pH:</b> {ph}<br>
        """

    # Ajouter un marqueur

    folium.CircleMarker(

        location=[latitude, longitude],

        radius=9,

        color=color,

        fill=True,

        fill_color=color,

        fill_opacity=0.8,

        tooltip=city,

        popup=folium.Popup(
            popup,
            max_width=300
        )

    ).add_to(morocco_map)

# Afficher les coordonnées au clic

morocco_map.add_child(
    folium.LatLngPopup()
)

# Sauvegarder la carte

output = Path("results/maps")

output.mkdir(parents=True, exist_ok=True)

morocco_map.save(
    str(output / "morocco_soil_map.html")
)

print("Map created successfully!")
