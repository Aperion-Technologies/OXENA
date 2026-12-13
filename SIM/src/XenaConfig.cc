#include "XenaConfig.hh"
#include "json.hh"

namespace xena {

static const Json& sub(const Json& j, const char* key) {
    static Json empty = Json::makeObj();
    const Json* p = j.find(key);
    return (p && p->isObj()) ? *p : empty;
}

Config ConfigLoad(const std::string& jsonPath) {
    Json j = Json::parseFile(jsonPath);
    Config c;

    c.world_material = j.strOr("world_material", "G4_AIR");
    c.tag_scope = j.strOr("tag_scope", "any");
    c.dump_hits = j.boolOr("dump_hits", false);

    const Json& src = sub(j, "source");
    c.source.type = src.strOr("type", "spectrum");
    c.source.spectrum_file = src.strOr("spectrum_file", "");
    c.source.energy_keV = src.numOr("energy_keV", 100.0);
    c.source.focal_radius_mm = src.numOr("focal_radius_mm", 0.5);

    const Json& sc = sub(j, "scan");
    c.scan.angles_deg = sc.numArrOr("angles_deg", {});
    c.scan.sod_mm = sc.numOr("sod_mm", 300.0);
    c.scan.sdd_mm = sc.numOr("sdd_mm", 450.0);
    c.scan.n_primaries_per_view = sc.longOr("n_primaries_per_view", 100000);
    c.scan.motion_subviews = sc.intOr("motion_subviews", 1);
    c.scan.motion_step_deg = sc.numOr("motion_step_deg", 1.0);
    if (c.scan.motion_subviews < 1) c.scan.motion_subviews = 1;

    const Json& ph = sub(j, "phantom");
    c.phantom.enabled = ph.boolOr("enabled", true);
    c.phantom.gdml_file = ph.strOr("gdml_file", "");
    const Json* prims = ph.find("primitives");
    if (prims && prims->isArr()) {
        for (const auto& p : prims->items) {
            PrimCfg pc;
            pc.type = p.strOr("type", "box");
            pc.center = p.numArrOr("center", {0, 0, 0});
            pc.size = p.numArrOr("size", {10, 10, 10});
            pc.radius_mm = p.numOr("radius_mm", 0.0);
            pc.height_mm = p.numOr("height_mm", 0.0);
            pc.material = p.strOr("material", "water");
            pc.density_g_cm3 = p.numOr("density_g_cm3", -1.0);
            c.phantom.prims.push_back(pc);
        }
    }

    const Json* mats = j.find("materials");
    if (mats && mats->isObj()) {
        for (const auto& kv : mats->members) {
            MaterialDef md;
            md.name = kv.first;
            md.nist = kv.second.strOr("nist", "");
            md.density_g_cm3 = kv.second.numOr("density_g_cm3", -1.0);
            const Json* els = kv.second.find("elements");
            if (els && els->isObj()) {
                for (const auto& e : els->members)
                    md.elements.emplace_back(e.first, e.second.isNum() ? e.second.number : 0.0);
            }
            c.materials.push_back(md);
        }
    }

    const Json& det = sub(j, "detector");
    c.detector.n_u = det.intOr("n_u", 64);
    c.detector.n_v = det.intOr("n_v", 64);
    c.detector.pixel_pitch_mm = det.numOr("pixel_pitch_mm", 1.0);
    c.detector.thickness_mm = det.numOr("thickness_mm", 3.0);
    c.detector.threshold_keV = det.numOr("threshold_keV", 5.0);
    const Json& res = sub(det, "resolution");
    c.detector.res.fwhm_frac_at_ref = res.numOr("fwhm_frac_at_ref", 0.07);
    c.detector.res.ref_keV = res.numOr("ref_keV", 662.0);
    c.detector.res.floor_frac = res.numOr("floor_frac", 0.0);

    c.bin_edges_keV = j.numArrOr("bin_edges_keV", {20, 40, 60, 80, 100, 120});

    return c;
}

int NBins(const Config& c) {
    return (int)c.bin_edges_keV.size() - 1;
}

}
