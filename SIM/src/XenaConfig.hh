#ifndef XENA_CONFIG_HH
#define XENA_CONFIG_HH

#include <string>
#include <vector>

namespace xena {

struct ResolutionCfg {
    double fwhm_frac_at_ref = 0.07;
    double ref_keV = 662.0;
    double floor_frac = 0.0;
};

struct SourceCfg {
    std::string type = "spectrum";
    std::string spectrum_file;
    double energy_keV = 100.0;
    double focal_radius_mm = 0.5;
};

struct ScanCfg {
    std::vector<double> angles_deg;
    double sod_mm = 300.0;
    double sdd_mm = 450.0;
    long n_primaries_per_view = 100000;
    int motion_subviews = 1;
    double motion_step_deg = 1.0;
};

struct PrimCfg {
    std::string type;
    std::vector<double> center = {0, 0, 0};
    std::vector<double> size;
    double radius_mm = 0.0;
    double height_mm = 0.0;
    std::string material;
    double density_g_cm3 = -1.0;
};

struct MaterialDef {
    std::string name;
    std::string nist;
    double density_g_cm3 = -1.0;
    std::vector<std::pair<std::string, double>> elements;
};

struct PhantomCfg {
    bool enabled = true;
    std::string gdml_file;
    std::vector<PrimCfg> prims;
};

struct DetectorCfg {
    int n_u = 64;
    int n_v = 64;
    double pixel_pitch_mm = 1.0;
    double thickness_mm = 3.0;
    double threshold_keV = 5.0;
    ResolutionCfg res;
};

struct Config {
    std::string world_material = "G4_AIR";
    SourceCfg source;
    ScanCfg scan;
    PhantomCfg phantom;
    std::vector<MaterialDef> materials;
    DetectorCfg detector;
    std::vector<double> bin_edges_keV;
    std::string tag_scope = "any";
    bool dump_hits = false;
};

Config ConfigLoad(const std::string& jsonPath);
int NBins(const Config& c);

}

#endif
