def density(mass_g,volume_ml):
    if mass_g<=0 or volume_ml<=0: raise ValueError("Mass and volume must be positive.")
    return mass_g/volume_ml
