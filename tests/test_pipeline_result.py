from foodweight.pipeline import PipelineResult
from foodweight.egg_portion import EggPortionResult
import foodweight.pipeline as pipeline
import numpy as np
from types import SimpleNamespace

def test_pipeline_result_has_optional_marker_zoom_overlay():
    result=PipelineResult("processed")
    assert hasattr(result,"marker_zoom_overlay")
    assert result.marker_zoom_overlay is None

def test_pipeline_integrates_whole_and_approximate_half_weight(monkeypatch):
    image=np.zeros((40,40,3),np.uint8)
    corners=np.array([[2,2],[12,2],[12,12],[2,12]],float)
    marker=SimpleNamespace(detected=True,corners=corners,overlay=image.copy(),zoom_overlay=None,marker_id=0,pixel_width=10,pixel_height=10)
    mask=np.ones((40,40),np.uint8)*255
    monkeypatch.setattr(pipeline,"detect_marker",lambda *args,**kwargs: marker)
    monkeypatch.setattr(pipeline,"segment_roi_foreground",lambda *args,**kwargs:(mask,{"raw_mask":mask,"kept_component_count":2,"rejected_components":[]}))
    monkeypatch.setattr(pipeline,"validate_mask",lambda *args,**kwargs: 100)
    monkeypatch.setattr(pipeline,"marker_scale_px_per_cm",lambda *args,**kwargs: 10.0)
    monkeypatch.setattr(pipeline,"rectify_full_scene",lambda *args,**kwargs:image.copy())
    monkeypatch.setattr(pipeline,"measure_mask",lambda *args,**kwargs:{"area_cm2":10.0,"length_cm":5.0,"width_cm":2.0})
    pieces=[{"result":EggPortionResult("whole egg",1.0,.94,"test"),"mask":mask,"bbox":(10,10,10,10)},
            {"result":EggPortionResult("half egg (approximate)",.5,.55,"test",approximate=True),"mask":mask,"bbox":(20,20,10,10)}]
    monkeypatch.setattr(pipeline,"detect_egg_portions",lambda *args,**kwargs:pieces)
    food={"food_name":"Boiled egg","folder_name":"egg","shape_model":"ellipsoid","whole_length_cm":5.5,"whole_width_cm":4.5,"average_height_cm":3.5,"density_g_ml":1.02}
    result=pipeline.process_image(image,food,marker_size_mm=10,roi=(0,0,40,40))
    assert result.total_egg_fraction==1.5
    assert result.weight_g is not None
