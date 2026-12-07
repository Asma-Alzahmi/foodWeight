import cv2
import numpy as np
from foodweight.aruco_detector import detect_marker
from foodweight.perspective import marker_scale_px_per_cm, rectify_full_scene
from foodweight.segmentation import polygon_mask, validate_mask
from foodweight.measurements import measure_mask
from foodweight.volume import slab, egg, spherical_cap

def synthetic_marker_image():
    d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker=np.zeros((100,100),np.uint8)
    cv2.aruco.generateImageMarker(d,0,100,marker,1)
    # Keep a generous white quiet zone around the complete marker.
    image=np.full((240,240,3),255,np.uint8)
    image[70:170,70:170]=cv2.cvtColor(marker,cv2.COLOR_GRAY2BGR)
    return image

def test_aruco_detection():
    result=detect_marker(synthetic_marker_image())
    assert result.detected and result.marker_id==0
    assert result.pixel_width>90 and result.pixel_height>90

def test_wrong_marker_is_rejected():
    result=detect_marker(synthetic_marker_image(),marker_id=1)
    assert not result.detected and "Expected marker ID" in result.error

def test_homography_scale():
    corners=np.array([[0,0],[100,0],[100,100],[0,100]],float)
    assert marker_scale_px_per_cm(corners,50)==20

def test_full_scene_rectification_keeps_marker_and_food():
    image=np.full((240,320,3),255,np.uint8)
    # Marker and a food-like brown rectangle are separate objects in one scene.
    marker=np.zeros((60,60),np.uint8)
    d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    cv2.aruco.generateImageMarker(d,0,60,marker,1)
    image[80:140,180:240]=cv2.cvtColor(marker,cv2.COLOR_GRAY2BGR)
    image[70:170,40:130]=(80,130,180)
    corners=np.array([[180,80],[240,80],[240,140],[180,140]],np.float32)
    warped=rectify_full_scene(image,corners,50,pixels_per_cm=10)
    assert warped.ndim==3 and warped.shape[0]>100 and warped.shape[1]>100
    # Both the dark marker and brown food survive the full-scene warp.
    assert np.count_nonzero(np.all(warped<80,axis=2))>50
    assert np.count_nonzero((warped[:,:,0]<150)&(warped[:,:,2]>120))>100

def test_segmentation_and_rectangle_area():
    mask=polygon_mask((200,200),[(20,30),(120,30),(120,80),(20,80)])
    assert validate_mask(mask)>0
    m=measure_mask(mask,10)
    # A filled raster polygon includes boundary pixels; 51.51 cm² is
    # consistent with the intended 10 cm x 5 cm rectangle at this scale.
    assert m["area_cm2"]==pytest.approx(50,abs=2)

def test_volume_formulas():
    assert slab(10,2)==20
    assert egg(2,2,2)==pytest.approx(4.1887902)
    # r=1 and h=1: pi*h/6*(3*r²+h²)=2*pi/3.
    assert spherical_cap(3.1415926535,1)==pytest.approx(2.0943951,rel=1e-5)

import pytest
