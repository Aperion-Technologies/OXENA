MATERIALS = {
    "water": {
        "nist": "G4_WATER",
        "density_g_cm3": 1.0,
        "elements": {"H": 0.1119, "O": 0.8881},
    },
    "air": {
        "nist": "G4_AIR",
        "density_g_cm3": 0.001205,
        "elements": {"C": 0.00012, "N": 0.755267, "O": 0.231781, "Ar": 0.012827},
    },
    "pmma": {
        "nist": "G4_PMMA",
        "density_g_cm3": 1.19,
        "elements": {"C": 0.5998, "H": 0.0805, "O": 0.3195},
    },
    "aluminium": {
        "nist": "G4_Al",
        "density_g_cm3": 2.699,
        "elements": {"Al": 1.0},
    },
    "iron": {
        "nist": "G4_Fe",
        "density_g_cm3": 7.874,
        "elements": {"Fe": 1.0},
    },
    "steel": {
        "nist": "G4_STAINLESS-STEEL",
        "density_g_cm3": 7.9,
        "elements": {"Fe": 0.746, "Cr": 0.169, "Ni": 0.085},
    },
    "copper": {
        "nist": "G4_Cu",
        "density_g_cm3": 8.96,
        "elements": {"Cu": 1.0},
    },
    "tungsten": {
        "nist": "G4_W",
        "density_g_cm3": 19.3,
        "elements": {"W": 1.0},
    },
    "lead": {
        "nist": "G4_Pb",
        "density_g_cm3": 11.35,
        "elements": {"Pb": 1.0},
    },
    "bone_icru44": {
        "nist": "",
        "density_g_cm3": 1.85,
        "elements": {"H": 0.0472, "C": 0.1443, "N": 0.0420, "O": 0.4459,
                     "Mg": 0.0022, "P": 0.1049, "Ca": 0.2149},
    },
}


def get(name: str) -> dict:
    if name not in MATERIALS:
        raise KeyError(f"unknown material '{name}', known: {sorted(MATERIALS)}")
    return MATERIALS[name]
