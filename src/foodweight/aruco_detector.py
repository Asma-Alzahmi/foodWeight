from dataclasses import dataclass
import cv2, numpy as np
@dataclass
class MarkerResult:
    detected: bool
    corners: object=None
    marker_id: int|None=None
    pixel_width: float|None=None
    pixel_height: float|None=None
    overlay: object=None
    zoom_overlay: object=None
    error: str|None=None
def detect_marker(image,marker_id=0,dictionary_name="DICT_4X4_50"):
    if image is None: return MarkerResult(False,error="Image could not be read.")
    d=cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,dictionary_name)); det=cv2.aruco.ArucoDetector(d,cv2.aruco.DetectorParameters())
    corners,ids,_=det.detectMarkers(image); overlay=image.copy()
    if ids is None: return MarkerResult(False,overlay=overlay,error="No ArUco marker detected.")
    ids=ids.ravel().tolist()
    if marker_id not in ids: return MarkerResult(False,overlay=overlay,error=f"Expected marker ID {marker_id} was not detected.")
    i=ids.index(marker_id); c=corners[i][0].astype(float)
    # These are the exact outer corners returned by OpenCV for the black marker square.
    cv2.aruco.drawDetectedMarkers(overlay,[corners[i]],np.array([[marker_id]]))
    # Keep the standard green polygon and ID label only in the user-facing overlay.
    # The raw corners remain unchanged; zoom_overlay is retained for diagnostics.
    x0,y0=np.floor(c.min(axis=0)).astype(int); x1,y1=np.ceil(c.max(axis=0)).astype(int); pad=max(30,int(0.35*max(x1-x0,y1-y0)))
    xa,ya=max(0,x0-pad),max(0,y0-pad); xb,yb=min(image.shape[1],x1+pad),min(image.shape[0],y1+pad)
    zoom=overlay[ya:yb,xa:xb].copy(); zoom=cv2.resize(zoom,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
    return MarkerResult(True,c,marker_id,float(np.linalg.norm(c[1]-c[0])),float(np.linalg.norm(c[2]-c[1])),overlay,zoom)
