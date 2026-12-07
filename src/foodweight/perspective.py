import cv2, numpy as np
def marker_scale_px_per_cm(corners,marker_size_mm):
    if not marker_size_mm or marker_size_mm<=0: raise ValueError("Verified marker size is required.")
    return float(np.mean([np.linalg.norm(corners[(i+1)%4]-corners[i]) for i in range(4)])/(marker_size_mm/10))
def rectify(image,corners,marker_size_mm,pixels_per_cm=20):
    s=marker_size_mm/10*pixels_per_cm; dst=np.array([[0,0],[s,0],[s,s],[0,s]],np.float32)
    return cv2.warpPerspective(image,cv2.getPerspectiveTransform(np.asarray(corners,np.float32),dst),(int(s),int(s)))
def rectify_full_scene(image,corners,marker_size_mm,pixels_per_cm=20,margin_px=80):
    """Warp the complete source scene while preserving the marker-plane scale."""
    c=np.asarray(corners,np.float32); s=marker_size_mm/10*pixels_per_cm
    base=np.array([[margin_px,margin_px],[margin_px+s,margin_px],[margin_px+s,margin_px+s],[margin_px,margin_px+s]],np.float32)
    h=cv2.getPerspectiveTransform(c,base); sh,w=image.shape[:2]
    source=np.array([[0,0],[w,0],[w,sh],[0,sh]],np.float32).reshape(-1,1,2)
    transformed=cv2.perspectiveTransform(source,h).reshape(-1,2); low=np.floor(transformed.min(axis=0)).astype(int); high=np.ceil(transformed.max(axis=0)).astype(int)
    if h.shape != (3,3):
        raise ValueError(f"Expected a 3x3 homography, received {h.shape}.")
    shift=np.array([[1,0,margin_px-low[0]],[0,1,margin_px-low[1]],[0,0,1]],np.float32)
    h2=shift@h
    size=(int(high[0]-low[0]+2*margin_px),int(high[1]-low[1]+2*margin_px))
    return cv2.warpPerspective(image,h2,size)
