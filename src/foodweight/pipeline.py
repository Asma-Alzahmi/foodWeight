from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np

from .aruco_detector import detect_marker
from .measurements import measure_mask
from .perspective import marker_scale_px_per_cm, rectify_full_scene
from .segmentation import segment_roi_foreground, segment_roi_grabcut, validate_mask
from .volume import egg_portions, slab, spherical_cap
from .egg_portion import detect_egg_portions

@dataclass
class PipelineResult:
    status: str
    warnings: list[str] = field(default_factory=list)
    marker_overlay: object = None
    marker_zoom_overlay: object = None
    rectified: object = None
    mask: object = None
    measurements: dict = field(default_factory=dict)
    volume_ml: float | None = None
    weight_g: float | None = None
    diagnostics: dict = field(default_factory=dict)
    boundary_overlay: object = None
    raw_segmentation_mask: object = None
    egg_portion: object = None
    egg_portions: list = field(default_factory=list)
    total_egg_fraction: float | None = None

def process_image(image, food, marker_size_mm=None, marker_id=0, roi=None, segmentation_method="ROI colour"):
    result=PipelineResult("processed")
    marker=detect_marker(image,marker_id=marker_id)
    result.marker_overlay=marker.overlay
    result.marker_zoom_overlay=marker.zoom_overlay
    if not marker.detected:
        result.status="refused"; result.warnings.append(marker.error or "Marker detection failed."); return result
    marker_size=float(marker_size_mm) if marker_size_mm else None
    result.diagnostics={"marker_id":marker.marker_id,"marker_pixel_side":float((marker.pixel_width+marker.pixel_height)/2),"marker_size_mm":marker_size}
    if roi is None: roi=(0,0,image.shape[1],image.shape[0])
    is_egg=str(food.get("food_name","")).lower()=="boiled egg" or str(food.get("folder_name","")).lower()=="egg"
    if segmentation_method=="GrabCut": mask,seg_debug=segment_roi_grabcut(image,roi,marker.corners,margin=30,preserve_components=is_egg,return_debug=True)
    else: mask,seg_debug=segment_roi_foreground(image,roi,marker.corners,margin=30,preserve_components=is_egg,return_debug=True)
    result.raw_segmentation_mask=seg_debug["raw_mask"]
    result.diagnostics.update({"raw_component_count":int(cv2.connectedComponentsWithStats(seg_debug["raw_mask"])[0]-1),"kept_component_count":seg_debug["kept_component_count"],"rejected_components":seg_debug["rejected_components"]})
    try: validate_mask(mask,marker.corners); result.mask=mask
    except ValueError as exc:
        result.status="partial"; result.warnings.append(str(exc)); result.mask=mask; return result
    if not marker_size_mm:
        result.status="partial"; result.warnings.append("Verified marker size is missing; area remains in pixels."); return result
    pxcm=marker_scale_px_per_cm(marker.corners,marker_size_mm)
    result.rectified=rectify_full_scene(image,marker.corners,marker_size_mm)
    result.measurements=measure_mask(mask,pxcm)
    result.diagnostics.update({"pixels_per_cm":pxcm,"mask_pixels":int(np.count_nonzero(mask)),"mask_coverage_percent":100*float(np.count_nonzero(mask))/mask.size})
    result.boundary_overlay=image.copy(); contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(result.boundary_overlay,contours,-1,(0,0,255),4)
    if is_egg:
        result.egg_portions=detect_egg_portions(mask,image)
        result.egg_portion=result.egg_portions[0]["result"] if len(result.egg_portions)==1 else None
        fractions=[piece["result"].fraction for piece in result.egg_portions]
        result.total_egg_fraction=sum(fractions) if fractions and all(f is not None for f in fractions) else None
        result.diagnostics.update({"egg_piece_count":len(result.egg_portions),"egg_fractions":fractions,"total_egg_fraction":result.total_egg_fraction})
        if not result.egg_portions or result.total_egg_fraction is None:
            result.status="partial"; result.warnings.append("Egg segmentation did not produce usable geometric portion estimates."); return result
        contours=[]
        for index,piece in enumerate(result.egg_portions,1):
            cs,_=cv2.findContours(piece["mask"],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            contours.extend(cs)
            x,y,w,h=piece["bbox"]; cv2.rectangle(result.boundary_overlay,(x,y),(x+w,y+h),(0,255,255),2); cv2.putText(result.boundary_overlay,str(index),(x,y-5),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,255),2)
    model=str(food.get("shape_model","")).lower(); height=food.get("average_height_cm","")
    if height in ("",None) or not model:
        result.status="partial"; result.warnings.append("Food height/geometry calibration is missing; volume was not calculated."); return result
    height=float(height); area=result.measurements["area_cm2"]
    if model in {"slab","prism"}: result.volume_ml=slab(area,height)
    elif model in {"cap","spherical_cap"}: result.volume_ml=spherical_cap(area,height)
    elif model in {"ellipsoid","egg"}:
        # Cut portions require calibrated whole-egg dimensions. Never apply a
        # fraction to an already-reduced visible ellipsoid.
        length=food.get("whole_length_cm",""); width=food.get("whole_width_cm","")
        if result.egg_portion is not None and (length in ("",None) or width in ("",None)):
            result.status="partial"; result.warnings.append("Whole-egg length and width calibration are missing; egg weight was suppressed."); return result
        length=float(length) if length not in ("",None) else result.measurements["length_cm"]
        width=float(width) if width not in ("",None) else result.measurements["width_cm"]
        # Validate and apply each piece fraction independently. The aggregate
        # may exceed 1.0 (for example, two whole eggs), so it must not be sent
        # through egg_portion() as one oversized fraction.
        fractions=[piece["result"].fraction for piece in result.egg_portions] if result.egg_portions else [1.0]
        result.volume_ml=egg_portions(length,width,height,fractions)
    else:
        result.status="partial"; result.warnings.append(f"Unsupported geometry model: {model}"); return result
    density=food.get("density_g_ml","")
    if density in ("",None):
        result.status="partial"; result.warnings.append("Measured food density is missing; weight was not calculated."); return result
    result.weight_g=result.volume_ml*float(density)
    return result
