def require_calibrated(food,marker_verified):
    if not marker_verified: return "Verified physical marker size is missing."
    if str(food.get("calibrated","false")).lower()!="true": return "Food calibration is missing; fit parameters first."
    return None
