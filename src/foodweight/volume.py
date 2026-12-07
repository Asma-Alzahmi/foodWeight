import math
def slab(area_cm2,height_cm): return area_cm2*height_cm
def egg(length_cm,width_cm,thickness_cm): return 4/3*math.pi*(length_cm/2)*(width_cm/2)*(thickness_cm/2)
def egg_portion(whole_length_cm, whole_width_cm, thickness_cm, fraction):
    """Whole/half/quarter volume from whole-egg calibration.

    P015 individually measured 3.0 cm; prediction explicitly uses the
    calibrated class height of 3.5 cm from foods.csv.
    """
    if not 0 < fraction <= 1:
        raise ValueError("Egg portion fraction must be between 0 and 1.")
    return egg(whole_length_cm, whole_width_cm, thickness_cm) * fraction
def egg_portions(whole_length_cm, whole_width_cm, thickness_cm, fractions):
    """Sum independently validated piece volumes; totals may exceed one egg."""
    return sum(egg_portion(whole_length_cm, whole_width_cm, thickness_cm, fraction) for fraction in fractions)
def spherical_cap(area_cm2,height_cm):
    r=math.sqrt(area_cm2/math.pi); return math.pi*height_cm/6*(3*r*r+height_cm*height_cm)
