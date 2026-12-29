"""Fixed pilot protocol. Changes require a new run and explicit disclosure."""

REVISION = "45e8b8738bd7f4b6275e49d074af18c7c1df5607"
FILENAME = "AGBD-Lite-val.h5"
SIZE = 1518491977
SHA256 = "9093820374d516b27671bd56489b49ed98d2cd8481f819f151ca6f47744cce65"
URL = f"https://huggingface.co/datasets/prs-eth/AGBD-Lite/resolve/{REVISION}/{FILENAME}"
REGIONS = ["Austria", "California", "Cuba", "FrenchGuiana", "Ghana", "Greece", "Nepal", "NewZealand", "Paraguay", "ShaanxiProvince", "UnitedRepublicofTanzania"]
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
OPTICAL = [f"s2_{b}_{s}" for s in ("mean", "std") for b in BANDS] + ["ndvi", "ndmi", "nbr", "ndre"]
TERRAIN = ["elevation_m", "slope_deg"]
RADAR = ["alos_hh_mean_db", "alos_hv_mean_db", "alos_hh_std_db", "alos_hv_std_db", "alos_hh_minus_hv_db"]
FEATURES = OPTICAL + TERRAIN + RADAR
SEED = 47
BLOCK_DEG = 0.25
EDGE_BUFFER_M = 1000.0
EXTERNAL_REGION = "Nepal"
ALPHA = 0.1
