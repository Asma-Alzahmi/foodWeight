import cv2, numpy as np
def measure_mask(mask,pixels_per_cm):
    if pixels_per_cm<=0: raise ValueError("Scale must be positive.")
    area=cv2.countNonZero(mask); n,_,stats,cent=cv2.connectedComponentsWithStats(mask); i=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    contour=max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea); w=stats[i,cv2.CC_STAT_WIDTH]; h=stats[i,cv2.CC_STAT_HEIGHT]
    return {"area_cm2":area/pixels_per_cm**2,"length_cm":w/pixels_per_cm,"width_cm":h/pixels_per_cm,"perimeter_cm":cv2.arcLength(contour,True)/pixels_per_cm,"centroid":tuple(cent[i])}
