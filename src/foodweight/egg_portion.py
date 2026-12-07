from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class EggPortionResult:
    category: str
    fraction: float | None
    confidence: float
    method: str
    warning: str | None = None
    approximate: bool = False

def _straight_edges(contour):
    peri=cv2.arcLength(contour,True); approx=cv2.approxPolyDP(contour,max(2.0,0.025*peri),True)
    flat=[]
    for a,b in zip(approx[:,0],np.roll(approx[:,0],-1,axis=0)):
        length=float(np.linalg.norm(b-a))
        if length>0.18*max(1.0,peri) and length>0.12*max(1.0,cv2.boundingRect(contour)[2]+cv2.boundingRect(contour)[3]): flat.append(length)
    return len(flat)

def _cut_edge_evidence(contour):
    peri=cv2.arcLength(contour,True)
    approx=cv2.approxPolyDP(contour,max(1.0,0.012*peri),True)
    lengths=[]
    for a,b in zip(approx[:,0],np.roll(approx[:,0],-1,axis=0)):
        length=float(np.linalg.norm(b-a))
        if length>=0.20*peri: lengths.append(length)
    return max(lengths,default=0.0)/max(peri,1.0)

def _oval_features(contour, area):
    """Return solidity and contour-to-fitted-ellipse area ratio."""
    hull=cv2.convexHull(contour)
    hull_area=cv2.contourArea(hull)
    solidity=area/hull_area if hull_area else 0.0
    if len(contour)<5:
        return solidity,0.0
    ellipse=cv2.fitEllipse(contour)
    (_, _),(major,minor),_=ellipse
    ellipse_area=np.pi*(major/2.0)*(minor/2.0)
    return solidity, area/ellipse_area if ellipse_area else 0.0

def detect_egg_portion(mask, image=None, min_confidence=0.78):
    """Conservative whole/half/quarter inference from a validated food mask.

    A flat edge is evidence of a cut, not proof of a half or quarter. The
    function refuses ambiguous contours instead of guessing from weight.
    """
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n<2: return EggPortionResult("undetermined",None,0.0,"contour", "Egg portion could not be determined reliably.")
    i=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA])); component=np.where(labels==i,255,0).astype(np.uint8)
    contours,_=cv2.findContours(component,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return EggPortionResult("undetermined",None,0.0,"contour", "Egg portion could not be determined reliably.")
    contour=max(contours,key=cv2.contourArea)
    # Small closing/opening removes pixel-scale notches and isolated boundary
    # spikes for classification only; the original mask remains unchanged.
    clean=cv2.morphologyEx(component,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    clean=cv2.morphologyEx(clean,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    clean_contours,_=cv2.findContours(clean,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if clean_contours: contour=max(clean_contours,key=cv2.contourArea)
    area=cv2.contourArea(contour); peri=cv2.arcLength(contour,True)
    if area<=0 or peri<=0: return EggPortionResult("undetermined",None,0.0,"contour", "Egg portion could not be determined reliably.")
    circularity=4*np.pi*area/(peri*peri); flat=_straight_edges(contour); cut_edge=_cut_edge_evidence(contour)
    solidity,ellipse_fill=_oval_features(contour,area)
    # Convex, mostly ellipse-filled masks are intact eggs even if one contour
    # segment is flattened or slightly irregular. This check intentionally
    # precedes straight-edge detection so one noisy segment cannot halve it.
    if solidity>=0.94 and ellipse_fill>=0.78 and circularity>=0.62:
        confidence=min(0.99,0.80+0.15*min(1.0,(ellipse_fill-0.78)/0.22))
        return EggPortionResult("whole egg",1.0,confidence,"convex ellipse fit")
    if flat==1 or cut_edge>=0.20:
        # A single long segment is only a candidate; require clearly degraded
        # ellipse fill and convexity before calling it a cut face.
        # Half-ellipses have a lower fitted-ellipse fill than intact eggs;
        # retain the cut-edge, curved-contour, and convexity gates together.
        confidence=0.84 if circularity>=0.76 and 0.84<=solidity<0.995 and 0.55<=ellipse_fill<0.84 else 0.55
        if confidence>=min_confidence: return EggPortionResult("half egg",0.5,confidence,"flat-cut contour with ellipse/convexity evidence")
    if flat==2:
        x,y,w,h=cv2.boundingRect(contour); fill=float(area)/max(1,w*h)
        # Two edges alone are insufficient: require a curved remainder and
        # reject rectangle-like masks whose fill ratio is close to one.
        if 0.15<=fill<=0.72 and circularity>=0.30 and solidity<0.94 and ellipse_fill<0.78:
            confidence=0.82
            if confidence>=min_confidence: return EggPortionResult("quarter egg",0.25,confidence,"curved-remainder/two-flat-edge contour")
    # Preserve a usable estimate for a recognizably egg-like piece when only
    # the confidence cutoff failed. This is explicitly approximate.
    if circularity>=0.55 and 0.75<=solidity<0.995 and ellipse_fill>=0.35 and (flat==1 or (cut_edge>=0.30 and circularity>=0.75)):
        return EggPortionResult("half egg (approximate)",0.5,0.55,"approximate geometric half",approximate=True)
    return EggPortionResult("undetermined",None,0.55,"contour", "Egg portion could not be determined reliably.")

def detect_egg_portions(mask, image=None, min_confidence=0.78, min_area_px=25):
    """Classify every sufficiently large disconnected egg component."""
    binary=(mask>0).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(binary)
    areas=stats[1:,cv2.CC_STAT_AREA] if n>1 else np.array([],dtype=np.int32)
    if not len(areas):
        return []
    threshold=max(int(min_area_px),int(areas.max()*0.01))
    pieces=[]
    for label,area in enumerate(areas,1):
        if int(area)<threshold: continue
        component=np.where(labels==label,255,0).astype(np.uint8)
        result=detect_egg_portion(component,image,min_confidence=min_confidence)
        x,y,w,h=stats[label,:4]
        pieces.append({"result":result,"mask":component,"bbox":(int(x),int(y),int(w),int(h)),"area_px":int(area)})
    return pieces
