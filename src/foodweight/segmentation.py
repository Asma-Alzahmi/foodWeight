import cv2, numpy as np
def segment_color(image,lower=(0,0,20),upper=(255,255,245)):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV); mask=cv2.inRange(hsv,np.array(lower),np.array(upper)); k=np.ones((5,5),np.uint8)
    return cv2.morphologyEx(mask,cv2.MORPH_OPEN,k)
def segment_grabcut(image,rect):
    mask=np.zeros(image.shape[:2],np.uint8); bgd=np.zeros((1,65),np.float64); fgd=np.zeros((1,65),np.float64)
    cv2.grabCut(image,mask,tuple(map(int,rect)),bgd,fgd,5,cv2.GC_INIT_WITH_RECT); return np.where((mask==2)|(mask==0),0,255).astype(np.uint8)

def _filter_components(mask, preserve_components=False, min_area_px=25, reject_boundary=False):
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    rejected=[]; kept=[]
    h,w=mask.shape[:2]
    for label in range(1,n):
        x,y,cw,ch,area=map(int,stats[label])
        reason=None
        if area<min_area_px: reason="below minimum area"
        elif reject_boundary and (x==0 or y==0 or x+cw>=w or y+ch>=h): reason="touches image boundary"
        if reason: rejected.append({"label":label,"area_px":area,"bbox":(x,y,cw,ch),"reason":reason})
        else: kept.append(label)
    if not preserve_components and kept:
        kept=[max(kept,key=lambda label:int(stats[label,cv2.CC_STAT_AREA]))]
    filtered=np.isin(labels,kept).astype(np.uint8)*255
    return filtered,rejected,len(kept)

def _exclude_marker(mask, polygon, margin):
    if polygon is None: return mask
    poly=np.asarray(polygon,np.float32)
    side=float(np.mean([np.linalg.norm(poly[(i+1)%4]-poly[i]) for i in range(4)]))
    # The detected corners bound the black ArUco square. Allow only a narrow
    # size-relative allowance for the printed quiet zone; the old 0.5-side
    # expansion removed nearby food and created artificial straight cuts.
    center=poly.mean(axis=0); pad=min(float(margin),0.15*side)
    expanded=center+(poly-center)*(1.0+2.0*pad/max(side,1.0))
    cv2.fillConvexPoly(mask,np.round(expanded).astype(np.int32),0)
    return mask

def segment_foreground(image, exclude_polygon=None, margin=20, preserve_components=False, return_debug=False):
    """Segment objects whose Lab colour differs from the image border background."""
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    h,w=image.shape[:2]; border=np.concatenate((lab[0,:,:],lab[-1,:,:],lab[:,0,:],lab[:,-1,:]))
    background=np.median(border,axis=0)
    distance=np.linalg.norm(lab.astype(np.float32)-background,axis=2).astype(np.uint8)
    # Otsu adapts to lighting and does not assume a white background.
    _,mask=cv2.threshold(distance,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if exclude_polygon is not None:
        poly=np.asarray(exclude_polygon,np.float32); center=poly.mean(axis=0); expanded=center+(poly-center)*(1+margin/max(1,float(np.linalg.norm(poly[0]-poly[2]))))
        cv2.fillConvexPoly(mask,np.round(expanded).astype(np.int32),0)
    kernel=np.ones((7,7),np.uint8); mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel); mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    _exclude_marker(mask,exclude_polygon,margin)
    raw=mask.copy(); mask,rejected,count=_filter_components(mask,preserve_components=preserve_components,reject_boundary=preserve_components)
    return (mask,{"raw_mask":raw,"rejected_components":rejected,"kept_component_count":count}) if return_debug else mask

def segment_roi_foreground(image, roi, exclude_polygon=None, margin=20, preserve_components=False, return_debug=False):
    """Segment against the support surface sampled from the ROI perimeter."""
    x,y,w,h=map(int,roi); x=max(0,x); y=max(0,y); w=min(w,image.shape[1]-x); h=min(h,image.shape[0]-y)
    if w<20 or h<20: raise ValueError("Food ROI is too small.")
    crop=image[y:y+h,x:x+w]; lab=cv2.cvtColor(crop,cv2.COLOR_BGR2LAB)
    border=np.concatenate((lab[0,:,:],lab[-1,:,:],lab[:,0,:],lab[:,-1,:])); bg=np.median(border,axis=0)
    distance=np.linalg.norm(lab.astype(np.float32)-bg,axis=2).astype(np.uint8)
    _,local=cv2.threshold(distance,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    local_polygon=None if exclude_polygon is None else np.asarray(exclude_polygon,np.float32)-np.array([x,y],np.float32)
    if exclude_polygon is not None:
        poly=np.asarray(exclude_polygon,np.float32)-np.array([x,y],np.float32); center=poly.mean(axis=0)
        expanded=center+(poly-center)*(1+margin/max(1,float(np.linalg.norm(poly[0]-poly[2]))))
        cv2.fillConvexPoly(local,np.round(expanded).astype(np.int32),0)
    k=np.ones((7,7),np.uint8); local=cv2.morphologyEx(local,cv2.MORPH_CLOSE,k); local=cv2.morphologyEx(local,cv2.MORPH_OPEN,k)
    _exclude_marker(local,local_polygon,margin)
    raw=local.copy(); local,rejected,count=_filter_components(local,preserve_components=preserve_components,reject_boundary=preserve_components)
    full=np.zeros(image.shape[:2],np.uint8); full[y:y+h,x:x+w]=local
    if return_debug:
        raw_full=np.zeros(image.shape[:2],np.uint8); raw_full[y:y+h,x:x+w]=raw
        return full,{"raw_mask":raw_full,"rejected_components":rejected,"kept_component_count":count}
    return full

def segment_roi_grabcut(image, roi, exclude_polygon=None, margin=20, iterations=5, preserve_components=False, return_debug=False):
    """Assisted fallback; ROI perimeter is definite background and marker is background."""
    x,y,w,h=map(int,roi); crop=image[y:y+h,x:x+w]; mask=np.full(crop.shape[:2],cv2.GC_PR_BGD,np.uint8)
    mask[[0,-1],:]=cv2.GC_BGD; mask[:,[0,-1]]=cv2.GC_BGD
    if exclude_polygon is not None:
        poly=np.asarray(exclude_polygon,np.float32)-np.array([x,y],np.float32); center=poly.mean(axis=0); expanded=center+(poly-center)*(1+margin/max(1,float(np.linalg.norm(poly[0]-poly[2]))))
        cv2.fillConvexPoly(mask,np.round(expanded).astype(np.int32),cv2.GC_BGD)
    # The interior remains probable foreground/background; GrabCut uses colour models.
    bgd=np.zeros((1,65),np.float64); fgd=np.zeros((1,65),np.float64)
    cv2.grabCut(crop,mask,None,bgd,fgd,iterations,cv2.GC_INIT_WITH_MASK)
    local=np.where((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD),255,0).astype(np.uint8)
    raw=local.copy(); local,rejected,count=_filter_components(local,preserve_components=preserve_components,reject_boundary=preserve_components)
    full=np.zeros(image.shape[:2],np.uint8); full[y:y+h,x:x+w]=local
    if return_debug:
        raw_full=np.zeros(image.shape[:2],np.uint8); raw_full[y:y+h,x:x+w]=raw
        return full,{"raw_mask":raw_full,"rejected_components":rejected,"kept_component_count":count}
    return full
def polygon_mask(shape,points):
    m=np.zeros(shape[:2],np.uint8); cv2.fillPoly(m,[np.asarray(points,np.int32)],255); return m
def validate_mask(mask, marker_polygon=None):
    area=int(np.count_nonzero(mask))
    if area<10: raise ValueError("Segmentation failed: food mask is empty or too small.")
    coverage=area/mask.size
    if coverage>0.75: raise ValueError(f"Segmentation failed: mask covers {coverage:.1%} of the image and likely selects background.")
    if marker_polygon is not None and np.any(cv2.fillPoly(np.zeros_like(mask),[np.asarray(marker_polygon,np.int32)],255)&mask):
        raise ValueError("Segmentation failed: food mask overlaps the marker region.")
    return area
