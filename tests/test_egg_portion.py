import cv2
import numpy as np
from foodweight.egg_portion import detect_egg_portion, detect_egg_portions

def mask_with(points):
    m=np.zeros((220,220),np.uint8); cv2.fillPoly(m,[np.asarray(points,np.int32)],255); return m

def test_whole_egg_like_contour():
    m=np.zeros((220,220),np.uint8); cv2.ellipse(m,(110,110),(55,75),0,0,360,255,-1)
    r=detect_egg_portion(m); assert r.category=="whole egg" and r.fraction==1.0

def test_whole_egg_with_minor_protrusion_and_flattened_bottom_is_not_half():
    m=np.zeros((260,220),np.uint8)
    cv2.ellipse(m,(110,125),(58,88),0,0,360,255,-1)
    # Segmentation-like boundary artifacts: a small upper-left bump and a
    # modestly flattened lower edge, with no cut-face geometry.
    cv2.circle(m,(58,67),7,255,-1)
    cv2.rectangle(m,(82,210),(138,218),255,-1)
    r=detect_egg_portion(m)
    assert r.category=="whole egg" and r.fraction==1.0

def test_half_egg_flat_cut():
    r=detect_egg_portion(mask_with([(55,60),(165,60),(165,145),(55,145)]))
    assert r.category in {"half egg","undetermined"}

def test_realistic_half_ellipse_with_nearly_straight_cut():
    m=np.zeros((220,220),np.uint8)
    cv2.ellipse(m,(110,120),(60,80),0,180,360,255,-1)
    cv2.rectangle(m,(50,120),(170,135),255,-1)
    r=detect_egg_portion(m)
    assert r.category=="half egg" and r.fraction==0.5

def test_rectangle_is_not_confident_quarter():
    r=detect_egg_portion(mask_with([(40,50),(180,50),(180,170),(40,170)]))
    assert r.category=="undetermined" and r.fraction is None

def test_quarter_like_curved_remainder_requires_evidence():
    m=np.zeros((220,220),np.uint8); pts=[(80,80),(150,80)]
    for a in np.linspace(0,np.pi/2,30): pts.append((80+70*np.cos(a),80+70*np.sin(a)))
    pts.extend([(80,150)])
    r=detect_egg_portion(mask_with(pts)); assert r.category in {"quarter egg","undetermined"}

def test_ambiguous_is_not_guessed():
    m=np.zeros((220,220),np.uint8); cv2.rectangle(m,(40,40),(180,180),255,-1)
    r=detect_egg_portion(m,min_confidence=.99); assert r.fraction is None

def test_empty_or_incorrect_mask_refuses():
    r=detect_egg_portion(np.zeros((100,100),np.uint8)); assert r.fraction is None

def test_multiple_whole_eggs_are_classified_individually():
    m=np.zeros((240,360),np.uint8)
    cv2.ellipse(m,(90,120),(45,65),0,0,360,255,-1)
    cv2.ellipse(m,(260,120),(45,65),0,0,360,255,-1)
    pieces=detect_egg_portions(m)
    assert len(pieces)==2
    assert [p["result"].fraction for p in pieces]==[1.0,1.0]

def test_small_noise_is_not_counted_as_an_egg_piece():
    m=np.zeros((240,240),np.uint8)
    cv2.ellipse(m,(120,120),(45,65),0,0,360,255,-1)
    cv2.circle(m,(20,20),2,255,-1)
    pieces=detect_egg_portions(m)
    assert len(pieces)==1 and pieces[0]["result"].fraction==1.0

def test_low_confidence_egg_like_piece_gets_approximate_fraction():
    m=np.zeros((220,220),np.uint8)
    cv2.ellipse(m,(110,120),(60,80),0,180,360,255,-1)
    cv2.rectangle(m,(50,120),(170,135),255,-1)
    r=detect_egg_portion(m,min_confidence=.99)
    assert r.fraction==0.5 and r.approximate
