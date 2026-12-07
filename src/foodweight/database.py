from pathlib import Path
import pandas as pd
TABLES={"foods":"foods.csv","portions":"portions.csv","images":"images.csv","predictions":"predictions.csv"}
def table_path(name,root): return Path(root)/"tables"/TABLES[name]
def read_table(name,root): return pd.read_csv(table_path(name,root))
def load_foods(root):
    frame=read_table("foods",root)
    numeric=("density_g_ml","density_sd_g_ml","average_height_cm","height_sd_cm","whole_length_cm","whole_width_cm","whole_length_sd_cm","whole_width_sd_cm")
    for column in numeric:
        if column in frame:
            frame[column]=pd.to_numeric(frame[column],errors="coerce")
    return frame
def load_food(root, food_id):
    rows=load_foods(root).loc[lambda frame: frame["food_id"] == food_id]
    if rows.empty: raise KeyError(f"Unknown food_id: {food_id}")
    return rows.iloc[0].to_dict()
def write_table(name,frame,root): frame.to_csv(table_path(name,root),index=False)
