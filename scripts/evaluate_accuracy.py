"""Evaluate the existing image-to-weight pipeline without changing the dataset."""
from pathlib import Path
import sys
import math

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodweight.database import load_foods
from foodweight.pipeline import process_image


def _metric_rows(rows, group, food_name="all"):
    selected=[r for r in rows if (group=="all" or r["split"]==group) and (food_name=="all" or r["food_category"]==food_name)]
    successful=[r for r in selected if r["prediction_status"]=="successful"]
    refused=sum(r["prediction_status"]=="refused" for r in selected)
    errors=sum(r["prediction_status"]=="error" for r in selected)
    abs_errors=[r["absolute_error_g"] for r in successful]
    pct_errors=[r["percentage_error_pct"] for r in successful if r["percentage_error_pct"] is not None]
    return {"split":group,"food_category":food_name,"images":len(selected),"successful_predictions":len(successful),"refused_predictions":refused,"error_predictions":errors,"coverage_pct":100*len(successful)/len(selected) if selected else None,"mae_g":sum(abs_errors)/len(abs_errors) if abs_errors else None,"mape_pct":sum(pct_errors)/len(pct_errors) if pct_errors else None}


def main():
    tables=ROOT/"data/tables"
    images=pd.read_csv(tables/"images.csv")
    portions=pd.read_csv(tables/"portions.csv")
    foods=load_foods(ROOT/"data")
    marker=pd.read_csv(ROOT/"data/calibration/marker_check.csv").iloc[0]
    marker_size=float(marker.average_mm) if str(marker.verified).lower()=="true" and str(marker.average_mm)!="" else None
    food_by_id={r["food_id"]:r for r in foods.to_dict("records")}
    portion_by_id={r["portion_id"]:r for r in portions.to_dict("records")}
    rows=[]
    for image_record in images.to_dict("records"):
        image_id=image_record["image_id"]; portion_id=image_record["portion_id"]
        portion=portion_by_id.get(portion_id); food=food_by_id.get(portion.get("food_id")) if portion else None
        actual=float(portion["actual_weight_g"]) if portion and str(portion.get("actual_weight_g","")).strip() else None
        path=ROOT/str(image_record.get("image_path","")).replace("\\","/")
        base={"image_id":image_id,"portion_id":portion_id,"food_category":food["food_name"] if food else "unknown","split":portion.get("split","") if portion else "","actual_weight_g":actual,"estimated_weight_g":None,"absolute_error_g":None,"percentage_error_pct":None,"prediction_status":"error","egg_piece_count":None,"egg_fractions":None,"error_message":None}
        try:
            image=cv2.imread(str(path)) if path.exists() else None
            if image is None: raise FileNotFoundError(str(path))
            if food is None or actual is None: raise ValueError("Missing portion or food record")
            result=process_image(image,food,marker_size_mm=marker_size)
            base["estimated_weight_g"]=result.weight_g
            base["egg_piece_count"]=result.diagnostics.get("egg_piece_count")
            base["egg_fractions"]=str(result.diagnostics.get("egg_fractions")) if result.diagnostics.get("egg_fractions") is not None else None
            if result.weight_g is not None and math.isfinite(float(result.weight_g)) and math.isfinite(actual):
                base["prediction_status"]="successful"; base["absolute_error_g"]=abs(result.weight_g-actual); base["percentage_error_pct"]=100*base["absolute_error_g"]/abs(actual) if actual else None
            elif result.status=="refused": base["prediction_status"]="refused"
            else: base["prediction_status"]="refused"
            if result.warnings: base["error_message"]=" | ".join(str(w) for w in result.warnings)
        except Exception as exc:
            base["error_message"]=str(exc)
        rows.append(base)
    result_frame=pd.DataFrame(rows)
    summary=[_metric_rows(rows,"all")]
    for split in sorted({r["split"] for r in rows}): summary.append(_metric_rows(rows,split))
    for food_name in sorted({r["food_category"] for r in rows}):
        summary.append(_metric_rows(rows,"all",food_name))
        for split in sorted({r["split"] for r in rows}): summary.append(_metric_rows(rows,split,food_name))
    out=ROOT/"results"; out.mkdir(exist_ok=True)
    result_frame.to_csv(out/"accuracy_results.csv",index=False)
    pd.DataFrame(summary).to_csv(out/"accuracy_summary.csv",index=False)
    print(f"Evaluated {len(result_frame)} images")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=="__main__": main()
