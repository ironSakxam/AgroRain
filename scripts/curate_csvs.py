from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RAW = DOCS / "Raw Datasets"
OUTPUT = DOCS / "curated Datasets"

PROVINCES = {
    "NP01": "Koshi",
    "NP02": "Madhesh",
    "NP03": "Bagmati",
    "NP04": "Gandaki",
    "NP05": "Lumbini",
    "NP06": "Karnali",
    "NP07": "Sudurpashchim",
}

DISTRICT_TO_PROVINCE = {
    "Arghakhanchi": "Lumbini", "Baglung": "Gandaki", "Baitadi": "Sudurpashchim",
    "Bajang": "Sudurpashchim", "Bajura": "Sudurpashchim", "Banke": "Lumbini",
    "Bara": "Madhesh", "Bardiya": "Lumbini", "Bhaktapur": "Bagmati",
    "Bhojpur": "Koshi", "Chitawan": "Bagmati", "Dadeldhura": "Sudurpashchim",
    "Dailekh": "Karnali", "Dang": "Lumbini", "Darchula": "Sudurpashchim",
    "Dhading": "Bagmati", "Dhankuta": "Koshi", "Dhanusa": "Madhesh",
    "Dolpa": "Karnali", "Dolkha": "Bagmati", "Doti": "Sudurpashchim",
    "Gorkha": "Gandaki", "Gulmi": "Lumbini", "Humla": "Karnali",
    "Ilam": "Koshi", "Jhapa": "Koshi", "Jumla": "Karnali",
    "Kailali": "Sudurpashchim", "Kanchanpur": "Sudurpashchim",
    "Kaski": "Gandaki", "Kathmandu": "Bagmati", "Khotang": "Koshi",
    "Kabhre": "Bagmati", "Kalikot": "Karnali", "Kapilvastu": "Lumbini",
    "Lamjung": "Gandaki", "Lalitpur": "Bagmati", "Mahottari": "Madhesh",
    "Makwanpur": "Bagmati", "Manang": "Gandaki", "Mugu": "Karnali",
    "Morang": "Koshi", "Mustang": "Gandaki", "Myagdi": "Gandaki",
    "Nawalparasi": None, "Nuwakot": "Bagmati", "Okhaldhunga": "Koshi",
    "Palpa": "Lumbini", "Panchther": "Koshi", "Parbat": "Gandaki",
    "Parsa": "Madhesh", "Pyuthan": "Lumbini", "Rasuwa": "Bagmati",
    "Routahat": "Madhesh", "Rukum": None, "Rupandehi": "Lumbini",
    "Salyan": "Karnali", "Sankhuwasabha": "Koshi", "Saptari": "Madhesh",
    "Sarlahi": "Madhesh", "Sindhuli": "Bagmati", "Siraha": "Madhesh",
    "Solukhumbu": "Koshi", "Sunsari": "Koshi", "Surkhet": "Karnali",
    "Syangja": "Gandaki", "Tanahun": "Gandaki", "Taplejung": "Koshi",
    "Terhathum": "Koshi", "Udayapur": "Koshi",
}

LEGACY_ZONE_TO_PROVINCE = {
    "Mechi": ("Koshi", "clear"),
    "Koshi": ("Koshi", "clear"),
    "Sagarmatha": ("Koshi", "clear"),
    "Janakpur": ("Madhesh", "clear"),
    "Bagmati": ("Bagmati", "clear"),
    "Gandaki": ("Gandaki", "clear"),
    "Dhawalagiri": ("Gandaki", "clear"),
    "Lumbini": ("Lumbini", "clear"),
    "Karnali": ("Karnali", "clear"),
    "Seti": ("Sudurpashchim", "clear"),
    "Mahakali": ("Sudurpashchim", "clear"),
    "Narayani": (None, "ambiguous"),
    "Rapti": (None, "ambiguous"),
    "Bheri": (None, "ambiguous"),
}


def write_csv(df, name):
    df.to_csv(OUTPUT / name, index=False)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Monthly climate: preserve district rows and also add province rollups.
    climate = pd.read_csv(RAW / "district_monthly_climate.csv")
    climate["district"] = climate["DISTRICT"].astype("string").str.strip()
    climate["province"] = climate["district"].map(DISTRICT_TO_PROVINCE)
    climate["date"] = pd.to_datetime(climate["DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    climate["source_admin_level"] = "district"
    climate["mapping_status"] = climate["province"].notna().map(
        lambda mapped: "mapped" if mapped else "needs_review"
    )

    standardized_climate = climate.copy()
    standardized_climate["district"] = standardized_climate["district"].str.replace(
        {"Chitawan": "Chitwan", "Panchther": "Panchthar",
         "Routahat": "Rautahat", "Dolkha": "Dolakha"},
        regex=False,
    )
    write_csv(standardized_climate, "district_monthly_climate_curated.csv")

    province_climate = standardized_climate.dropna(subset=["province"]).copy()
    province_climate = province_climate.groupby(
        ["province", "date"], as_index=False
    ).agg({
        "PRECTOT": "mean",
        "T2M": "mean",
        "RH2M": "mean",
        "PS": "mean",
        "WS10M": "mean",
    })
    province_climate = province_climate.rename(columns={
        "PRECTOT": "rainfall_mm",
        "T2M": "temperature_c",
        "RH2M": "humidity_percent",
        "PS": "pressure_kpa",
        "WS10M": "wind_speed_10m",
    })
    province_climate["aggregation"] = "mean_of_available_districts"
    province_climate["source_admin_level"] = "district_monthly"
    write_csv(province_climate, "province_monthly_climate_curated.csv")

    # Legacy 14-zone rainfall: preserve the zone, add province metadata, and
    # aggregate only unambiguous zones into province totals.
    zone_frames = []
    legacy_dir = RAW / "Rainfall Datasets"
    for path in sorted(legacy_dir.glob("*.csv")):
        frame = pd.read_csv(path).rename(columns={"district": "legacy_zone"})
        frame["legacy_zone"] = frame["legacy_zone"].astype("string").str.strip()
        frame["province"] = frame["legacy_zone"].map(
            lambda zone: LEGACY_ZONE_TO_PROVINCE.get(zone, (None, "unknown"))[0]
        )
        frame["mapping_status"] = frame["legacy_zone"].map(
            lambda zone: LEGACY_ZONE_TO_PROVINCE.get(zone, (None, "unknown"))[1]
        )
        frame["source_file"] = path.name
        write_csv(frame, f"{path.stem}_curated.csv")
        zone_frames.append(frame)

    zone_all = pd.concat(zone_frames, ignore_index=True)
    write_csv(zone_all, "legacy_14_zone_rainfall_2015_2026_curated.csv")
    province_zone = zone_all.dropna(subset=["province"]).copy()
    province_zone = province_zone.groupby(
        ["province", "date"], as_index=False
    ).agg(rainfall_mm=("rainfall_mm", "mean"))
    province_zone["aggregation"] = "mean_of_mapped_unambiguous_legacy_zones"
    province_zone["source_admin_level"] = "legacy_zone"
    write_csv(province_zone, "province_daily_rainfall_legacy_zones_curated.csv")

    # National rainfall: add explicit national geography.
    national = pd.read_csv(RAW / "Nepal_National_Rainfall_2015_2026.csv")
    national["province"] = "Nepal"
    national["source_admin_level"] = "national"
    write_csv(national, "nepal_national_rainfall_2015_2026_curated.csv")

    # Province-level subnational rainfall files: keep province PCodes and names.
    for name in ("npl-rainfall-subnat-full.csv", "npl-rainfall-subnat-5ytd.csv"):
        frame = pd.read_csv(RAW / name)
        province = frame.loc[frame["adm_level"].eq(1)].copy()
        province["province"] = province["PCODE"].map(PROVINCES)
        province["source_admin_level"] = "province"
        province["mapping_status"] = province["province"].notna().map(
            lambda mapped: "mapped" if mapped else "needs_review"
        )
        write_csv(province, f"{Path(name).stem}_province_curated.csv")

    # Report unmapped districts/zones for review.
    unmapped_climate = sorted(standardized_climate.loc[
        standardized_climate["province"].isna(), "district"
    ].dropna().unique())
    unmapped_zones = sorted(
        zone_all.loc[
            zone_all["mapping_status"].isin(["ambiguous", "unknown"]), "legacy_zone"
        ]
        .dropna().unique()
    )
    manifest = pd.DataFrame([
        {"check": "climate_districts_needing_review", "count": len(unmapped_climate),
         "values": "; ".join(unmapped_climate)},
        {"check": "legacy_zones_not_assigned_to_one_province", "count": len(unmapped_zones),
         "values": "; ".join(unmapped_zones)},
    ])
    write_csv(manifest, "curation_manifest.csv")

    print(f"Curated CSV outputs written to: {OUTPUT}")
    print(manifest.to_string(index=False))


if __name__ == "__main__":
    main()
