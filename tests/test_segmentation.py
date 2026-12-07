import cv2
import numpy as np
import pytest
from foodweight.segmentation import validate_mask
from foodweight.segmentation import segment_foreground, segment_roi_foreground

def test_empty_mask_refuses():
    with pytest.raises(ValueError,match="Segmentation failed"):
        validate_mask(np.zeros((20,20),np.uint8))

def test_foreground_rejects_uniform_background_and_excludes_marker():
    image=np.full((120,160,3),235,np.uint8)
    image[35:95,25:75]=(70,120,170)
    marker=np.array([[90,40],[120,40],[120,70],[90,70]],np.float32)
    mask=segment_foreground(image,marker,margin=10)
    assert 0 < np.count_nonzero(mask) < image.shape[0]*image.shape[1]*0.5
    assert np.count_nonzero(mask[40:70,90:120])==0

def test_brown_support_white_border_pale_food():
    image=np.full((180,240,3),245,np.uint8)
    image[20:160,30:210]=(70,80,100)  # brown support in BGR
    image[55:135,65:150]=(205,220,235) # pale food
    marker=np.array([[165,75],[195,75],[195,105],[165,105]],np.float32)
    mask=segment_roi_foreground(image,(30,20,180,140),marker,margin=10)
    assert np.count_nonzero(mask[55:135,65:150])>400
    assert np.count_nonzero(mask[:20])==0
    assert np.count_nonzero(mask[75:105,165:195])==0

def test_preserve_components_keeps_multiple_food_pieces():
    image=np.full((180,240,3),245,np.uint8)
    image[30:90,30:80]=(70,80,100)
    image[100:145,150:190]=(70,80,100)
    mask=segment_foreground(image,preserve_components=True)
    n,_,_,_=cv2.connectedComponentsWithStats(mask)
    assert n-1==2

def test_marker_exclusion_keeps_nearby_egg_components_complete():
    image=np.zeros((220,320,3),np.uint8)
    # Printed white border plus black ArUco square.
    image[80:140,80:140]=255
    image[90:130,90:130]=0
    cv2.ellipse(image,(185,110),(35,48),0,0,360,(190,190,190),-1)
    cv2.ellipse(image,(270,110),(25,36),0,0,360,(190,190,190),-1)
    corners=np.array([[90,90],[130,90],[130,130],[90,130]],np.float32)
    mask=segment_foreground(image,corners,margin=30,preserve_components=True)
    marker=np.zeros(mask.shape,np.uint8); cv2.fillConvexPoly(marker,corners.astype(np.int32),255)
    assert np.count_nonzero(mask & marker)==0
    n,_,stats,_=cv2.connectedComponentsWithStats(mask)
    assert n-1==2
    boxes=[stats[i] for i in range(1,n)]
    assert all(int(box[2])>20 and int(box[3])>20 for box in boxes)
