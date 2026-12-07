from pathlib import Path
import csv, re
ROOT=Path(__file__).resolve().parents[1]
def main():
    t=ROOT/"data/tables"; config=(ROOT/"config/settings.yaml").read_text(encoding="utf-8"); active=set(re.findall(r"F\d{2}",re.search(r"active_food_ids:\s*\[([^]]+)\]",config).group(1))); target_p=int(re.search(r"target_portions:\s*(\d+)",config).group(1)); target_i=int(re.search(r"target_images:\s*(\d+)",config).group(1)); required={"foods.csv":["food_id","folder_name","shape_model","calibrated"],"portions.csv":["portion_id","food_id","split"],"images.csv":["image_id","portion_id","processing_status"],"predictions.csv":[]}; errors=[]
    def read(name):
        with (t/name).open(newline="",encoding="utf-8") as f: return list(csv.DictReader(f))
    for f,cols in required.items():
        p=t/f
        if not p.exists(): errors.append(f"Missing {f}"); continue
        with p.open(newline="",encoding="utf-8") as h: fields=csv.DictReader(h).fieldnames or []
        errors += [f"{f}: missing column {c}" for c in cols if c not in fields]
    if errors: print("INVALID DATASET\n"+"\n".join(errors)); raise SystemExit(1)
    foods=read("foods.csv"); portions=read("portions.csv"); images=read("images.csv")
    food_ids={r["food_id"] for r in foods}; portion_ids={r["portion_id"] for r in portions}
    if not active.issubset(food_ids): errors.append(f"Missing configured active foods: {sorted(active-food_ids)}")
    if len({r["food_id"] for r in foods}&active)!=len(active): errors.append("Active food configuration mismatch")
    if len({r["portion_id"] for r in portions})!=len(portions) or len({r["image_id"] for r in images})!=len(images): errors.append("Duplicate IDs")
    if not {r["food_id"] for r in portions}.issubset(active): errors.append("Portion references inactive/unknown food")
    if not {r["portion_id"] for r in images}.issubset(portion_ids): errors.append("Invalid portion references")
    missing=sum(1 for r in images if r.get("image_path") and not (ROOT/r["image_path"]).exists())
    if missing: errors.append(f"{missing} image paths do not exist")
    count_note=f"Actual counts: {len(foods)} foods, {len(portions)} portions, {len(images)} image records; targets: {target_p} portions/{target_i} images."
    print(("INVALID DATASET\n"+"\n".join(errors)+"\n"+count_note) if errors else "VALID DATASET\n"+count_note)
    if errors: raise SystemExit(1)
if __name__=="__main__": main()
