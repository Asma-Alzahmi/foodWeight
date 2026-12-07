from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=ROOT/"data/tables/portions.csv"; d=pd.read_csv(p); rng=np.random.default_rng(42); d["split"]=""
    for _,g in d.groupby("food_id"):
        ids=g.portion_id.to_numpy(); rng.shuffle(ids); cut=max(1,round(len(ids)*.7)); d.loc[d.portion_id.isin(ids[:cut]),"split"]="development"; d.loc[d.portion_id.isin(ids[cut:]),"split"]="test"
    d.to_csv(p,index=False); print("Assigned portion-level development/test splits with seed 42.")
if __name__=="__main__": main()
