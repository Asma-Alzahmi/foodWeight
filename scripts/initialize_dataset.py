from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parents[1]
foods=[("F01","Toast slice","toast","G1 regular","slab"),("F02","Cheese slice","cheese","G1 regular","slab"),("F03","Boiled egg","egg","G1 regular","ellipsoid"),("F04","Stacked cheese","stacked_cheese","G3 stacked","slab")]
def ensure(path,fields,rows=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open("w",newline="",encoding="utf-8") as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows or [])
def main():
    for p in ["data/images","data/masks/manual","data/masks/automatic","data/calibration","data/synthetic","results/overlays","results/predictions","results/graphs"]: (ROOT/p).mkdir(parents=True,exist_ok=True)
    for _,_,folder,_,_ in foods: (ROOT/"data/images"/folder).mkdir(exist_ok=True)
    ff=["food_id","food_name","folder_name","difficulty_group","shape_model","density_type","density_g_ml","density_sd_g_ml","average_height_cm","height_sd_cm","thickness_ratio","mound_height_radius_ratio","calibrated"]
    ensure(ROOT/"data/tables/foods.csv",ff,[dict(zip(ff,[a,b,c,d,e,"", "","","","","","","false"])) for a,b,c,d,e in foods])
    pf=["portion_id","food_id","portion_size","session_id","weight_1_g","weight_2_g","weight_3_g","actual_weight_g","weight_after_g","length_cm","width_cm","height_cm","reference_volume_ml","density_measurement_type","split","notes"]
    rows=[]
    for j,(fid,*_) in enumerate(foods):
        for k,size in enumerate(["small","small","medium","medium","large","large"]): rows.append(dict(zip(pf,[f"P{j*6+k+1:03}",fid,size,"",*([""]*11)])))
    ensure(ROOT/"data/tables/portions.csv",pf,rows)
    imf=["image_id","portion_id","image_filename","image_path","planned_view","camera_angle_deg","camera_distance_cm","marker_size_mm","marker_plane_offset_mm","session_id","capture_date","processing_status","notes"]
    rows=[]
    for i in range(36):
        for k,v in enumerate(["overhead","oblique","oblique"]): rows.append(dict(zip(imf,[f"IMG{i*3+k+1:03}",f"P{i+1:03}","","",v,"","","","","","","awaiting_image",""])))
    ensure(ROOT/"data/tables/images.csv",imf,rows)
    pred=["prediction_id","image_id","food_id","marker_detected","segmentation_method","area_cm2","length_cm","width_cm","estimated_height_cm","estimated_volume_ml","density_g_ml","predicted_weight_g","actual_weight_g","absolute_error_g","percentage_error","uncertainty_lower_g","uncertainty_upper_g","status","refusal_reason"]
    ensure(ROOT/"data/tables/predictions.csv",pred)
    ensure(ROOT/"data/calibration/marker_check.csv",["marker_id","dictionary","nominal_size_mm","top_mm","bottom_mm","left_mm","right_mm","average_mm","verified"])
    ensure(ROOT/"data/calibration/scale_checks.csv",["session_id","reference_weight_g","reading_1_g","reading_2_g","reading_3_g","passed","notes"])
    def count_rows(path):
        if not path.exists(): return 0
        with path.open(newline="",encoding="utf-8") as f: return max(0,sum(1 for _ in f)-1)
    foods_rows=count_rows(ROOT/"data/tables/foods.csv"); portions_rows=count_rows(ROOT/"data/tables/portions.csv"); images_rows=count_rows(ROOT/"data/tables/images.csv"); predictions_rows=count_rows(ROOT/"data/tables/predictions.csv")
    print(f"Existing dataset preserved: {foods_rows} foods, {portions_rows} portions, {images_rows} image records, {predictions_rows} predictions.")
    print("No populated table was overwritten or reset.")
if __name__=="__main__": main()
