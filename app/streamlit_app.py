import streamlit as st
from pathlib import Path
import pandas as pd
import cv2
import sys
# Resolve the project root before adding the source tree to sys.path.
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from foodweight.pipeline import process_image
from foodweight.database import load_foods
st.set_page_config(page_title="Food Weight Estimation",layout="wide")
foods=load_foods(root/"data")
st.title("Food Weight Estimation")
st.warning("No values are invented; calibration is required before weight estimation.")
page=st.sidebar.radio("Page",["Dashboard","Estimate Weight","Evaluation"])
if page=="Dashboard":
    st.metric("Food types",len(foods)); st.metric("Planned portions",len(pd.read_csv(root/"data/tables/portions.csv"))); st.metric("Collected photographs",int(pd.read_csv(root/"data/tables/images.csv").image_path.fillna("").ne("").sum()))
elif page=="Estimate Weight":
    selected=st.selectbox("Food",foods.food_name)
    method=st.selectbox("Segmentation method",["ROI colour","GrabCut"])
    upload=st.file_uploader("Upload photograph",type=["jpg","jpeg","png"])
    if upload is not None:
        data=upload.getvalue(); image=cv2.imdecode(__import__('numpy').frombuffer(data,__import__('numpy').uint8),cv2.IMREAD_COLOR)
        ih,iw=image.shape[:2]
        st.caption("Select a region containing the food and its nearby support surface; exclude distant white paper where possible.")
        rx=st.slider("ROI left",0,iw-20,0); ry=st.slider("ROI top",0,ih-20,0)
        rw=st.slider("ROI width",20,iw-rx,iw-rx); rh=st.slider("ROI height",20,ih-ry,ih-ry)
        food=foods.loc[foods.food_name==selected].iloc[0].to_dict()
        marker=pd.read_csv(root/"data/calibration/marker_check.csv").iloc[0]
        marker_size=float(marker.average_mm) if str(marker.verified).lower()=="true" and str(marker.average_mm)!="" else None
        result=process_image(image,food,marker_size_mm=marker_size,roi=(rx,ry,rw,rh),segmentation_method=method)
        st.subheader("Processing stages")
        st.image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),caption="Original photograph")
        if result.marker_overlay is not None: st.image(cv2.cvtColor(result.marker_overlay,cv2.COLOR_BGR2RGB),caption="ArUco detection overlay")
        marker_zoom=getattr(result,"marker_zoom_overlay",None)
        if result.rectified is not None: st.image(cv2.cvtColor(result.rectified,cv2.COLOR_BGR2RGB),caption="Perspective-corrected marker-plane view")
        if result.mask is not None: st.image(result.mask,caption="Food segmentation mask")
        if result.raw_segmentation_mask is not None: st.image(result.raw_segmentation_mask,caption="Raw segmentation mask before component filtering")
        if result.boundary_overlay is not None: st.image(cv2.cvtColor(result.boundary_overlay,cv2.COLOR_BGR2RGB),caption="Segmentation boundary overlay")
        if result.diagnostics:
            st.json(result.diagnostics)
        if result.egg_portions:
            st.subheader("Automatic egg portion")
            st.write(f"Detected pieces: **{len(result.egg_portions)}**")
            for index,piece in enumerate(result.egg_portions,1):
                portion=piece["result"]
                label=f"{portion.category} (approximate)" if getattr(portion,"approximate",False) else portion.category
                st.write(f"Piece {index}: **{label}** — fraction **{portion.fraction if portion.fraction is not None else 'not applied'}**, confidence **{portion.confidence:.2f}**")
            st.write(f"Total equivalent eggs: **{result.total_egg_fraction if result.total_egg_fraction is not None else 'incomplete'}**")
        for warning in result.warnings: st.warning(warning)
        if result.measurements:
            st.metric("Footprint area (cm²)",f"{result.measurements['area_cm2']:.2f}")
        if result.volume_ml is not None: st.metric("Estimated volume (mL)",f"{result.volume_ml:.2f}")
        if result.weight_g is not None: st.metric("Estimated weight (g)",f"{result.weight_g:.2f}")
        out=root/"results/diagnostics"; out.mkdir(parents=True,exist_ok=True); stem=Path(upload.name).stem
        cv2.imwrite(str(out/f"{stem}_marker.jpg"),result.marker_overlay)
        if marker_zoom is not None: cv2.imwrite(str(out/f"{stem}_marker_zoom.jpg"),marker_zoom)
        if result.rectified is not None: cv2.imwrite(str(out/f"{stem}_rectified.jpg"),result.rectified)
        if result.mask is not None: cv2.imwrite(str(out/f"{stem}_mask.png"),result.mask)
        if result.boundary_overlay is not None: cv2.imwrite(str(out/f"{stem}_boundary.jpg"),result.boundary_overlay)
else:
    st.info("No real evaluation data available yet.")
