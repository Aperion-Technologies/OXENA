#include "DetectorConstruction.hh"

#include <cmath>
#include <map>

#include "G4Box.hh"
#include "G4Exception.hh"
#include "G4GDMLParser.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4Orb.hh"
#include "G4PVPlacement.hh"
#include "G4SystemOfUnits.hh"
#include "G4Tubs.hh"
#include "G4VSolid.hh"

#include "DetectorSD.hh"

XENADetectorConstruction::XENADetectorConstruction(const xena::Config& cfg, bool flatMode)
    : fCfg(cfg), fFlatMode(flatMode) {}

G4Material* XENADetectorConstruction::BuildMaterial(const xena::MaterialDef& md) {
    G4Material* base = nullptr;
    if (!md.nist.empty())
        base = fNist->FindOrBuildMaterial(md.nist, false);
    if (base) {
        if (md.density_g_cm3 <= 0 ||
            std::abs(base->GetDensity() / (g / cm3) - md.density_g_cm3) < 1e-9)
            return base;
        const auto* elems = base->GetElementVector();
        const G4double* fracs = base->GetFractionVector();
        auto* m = new G4Material("xena_" + md.name + "_rho", md.density_g_cm3 * g / cm3,
                                 (int)elems->size(), base->GetState(),
                                 base->GetTemperature(), base->GetPressure());
        for (size_t i = 0; i < elems->size(); ++i)
            m->AddElement(const_cast<G4Element*>((*elems)[i]), fracs[i]);
        return m;
    }
    if (md.elements.empty() || md.density_g_cm3 <= 0) {
        G4ExceptionDescription ed;
        ed << "Material '" << md.name << "': unknown NIST name '" << md.nist
           << "' and no elements/density fallback";
        G4Exception("XENADetectorConstruction", "XENA_MAT01", FatalException, ed);
    }
    auto* m = new G4Material("xena_" + md.name, md.density_g_cm3 * g / cm3,
                             (int)md.elements.size(), kStateSolid);
    for (const auto& el : md.elements) {
        G4Element* e = fNist->FindOrBuildElement(el.first);
        if (!e) {
            G4ExceptionDescription ed;
            ed << "Unknown element symbol: " << el.first;
            G4Exception("XENADetectorConstruction", "XENA_MAT03", FatalException, ed);
        }
        m->AddElement(e, el.second);
    }
    return m;
}

G4VPhysicalVolume* XENADetectorConstruction::Construct() {
    fNist = G4NistManager::Instance();

    std::map<std::string, G4Material*> mats;
    for (const auto& md : fCfg.materials) mats[md.name] = BuildMaterial(md);
    G4Material* worldMat = fNist->FindOrBuildMaterial(fCfg.world_material);
    if (!worldMat) worldMat = fNist->FindOrBuildMaterial("G4_Galactic");

    const double sod = fCfg.scan.sod_mm * mm;
    const double sdd = fCfg.scan.sdd_mm * mm;
    const double detX = sdd - sod;
    const double halfU = 0.5 * fCfg.detector.n_u * fCfg.detector.pixel_pitch_mm * mm;
    const double halfV = 0.5 * fCfg.detector.n_v * fCfg.detector.pixel_pitch_mm * mm;

    double phantomExt = 0.0;
    for (const auto& p : fCfg.phantom.prims) {
        double ex = 0, ey = 0, ez = 0;
        if (p.type == "box") {
            ex = 0.5 * (p.size.size() > 0 ? p.size[0] : 0);
            ey = 0.5 * (p.size.size() > 1 ? p.size[1] : 0);
            ez = 0.5 * (p.size.size() > 2 ? p.size[2] : 0);
        } else if (p.type == "cylinder") {
            ex = ey = p.radius_mm;
            ez = 0.5 * p.height_mm;
        } else if (p.type == "sphere") {
            ex = ey = ez = p.radius_mm;
        }
        double cx = p.center.size() > 0 ? p.center[0] : 0;
        double cy = p.center.size() > 1 ? p.center[1] : 0;
        double cz = p.center.size() > 2 ? p.center[2] : 0;
        phantomExt = std::max(phantomExt,
                              std::sqrt((cx + ex) * (cx + ex) + (cy + ey) * (cy + ey) +
                                        (cz + ez) * (cz + ez)));
    }

    const double worldHX = sdd + 150 * mm;
    const double worldHY = std::max(std::max(halfU, halfV), phantomExt) + 150 * mm;
    const double worldHZ = std::max(std::max(halfV, phantomExt), 100 * mm) + 150 * mm;

    auto* worldSolid = new G4Box("World", worldHX, worldHY, worldHZ);
    auto* worldLV = new G4LogicalVolume(worldSolid, worldMat, "World");
    auto* worldPV = new G4PVPlacement(nullptr, G4ThreeVector(), worldLV, "World",
                                      nullptr, false, 0);

    auto* detSolid = new G4Box("Detector",
                               0.5 * fCfg.detector.thickness_mm * mm, halfU, halfV);
    G4Material* detMat = fNist->FindOrBuildMaterial("G4_Galactic");
    fDetLV = new G4LogicalVolume(detSolid, detMat, "Detector");
    new G4PVPlacement(nullptr, G4ThreeVector(detX, 0, 0), fDetLV, "DetectorPV",
                      worldLV, false, 0);
    auto* sd = new XENADetectorSD("DetectorSD/XENA");
    fDetLV->SetSensitiveDetector(sd);

    if (!fFlatMode) {
        if (!fCfg.phantom.gdml_file.empty()) {
            G4GDMLParser parser;
            parser.Read(fCfg.phantom.gdml_file, false);
            G4VPhysicalVolume* gWorldPV = parser.GetWorldVolume();
            G4LogicalVolume* gWorld = gWorldPV->GetLogicalVolume();
            fPhantomRot = new G4RotationMatrix();
            auto* pv = new G4PVPlacement(fPhantomRot, G4ThreeVector(), gWorld,
                                         "phantom_gdml", worldLV, false, 0);
            fPhantomPVs.push_back(pv);
            fPhantomCenters.emplace_back(0, 0, 0);
        } else {
            fPhantomRot = new G4RotationMatrix();
            int i = 0;
            for (const auto& p : fCfg.phantom.prims) {
                std::string name = "phantom_prim_" + std::to_string(i++);
                G4VSolid* solid = nullptr;
                if (p.type == "box") {
                    solid = new G4Box(name,
                                      0.5 * (p.size.size() > 0 ? p.size[0] * mm : 1 * mm),
                                      0.5 * (p.size.size() > 1 ? p.size[1] * mm : 1 * mm),
                                      0.5 * (p.size.size() > 2 ? p.size[2] * mm : 1 * mm));
                } else if (p.type == "cylinder") {
                    solid = new G4Tubs(name, 0.0, p.radius_mm * mm,
                                       0.5 * p.height_mm * mm, 0.0, 2 * CLHEP::pi);
                } else if (p.type == "sphere") {
                    solid = new G4Orb(name, p.radius_mm * mm);
                } else {
                    G4ExceptionDescription ed;
                    ed << "Unknown primitive type: " << p.type;
                    G4Exception("XENADetectorConstruction", "XENA_GEO01", FatalException, ed);
                }
                auto it = mats.find(p.material);
                G4Material* mat = (it != mats.end()) ? it->second
                                                     : fNist->FindOrBuildMaterial("G4_WATER");
                auto* lv = new G4LogicalVolume(solid, mat, name + "_lv");
                G4ThreeVector center(p.center.size() > 0 ? p.center[0] * mm : 0,
                                     p.center.size() > 1 ? p.center[1] * mm : 0,
                                     p.center.size() > 2 ? p.center[2] * mm : 0);
                auto* pv = new G4PVPlacement(fPhantomRot, center, lv, name, worldLV,
                                             false, 0);
                fPhantomPVs.push_back(pv);
                fPhantomCenters.push_back(center);
                fPhantomLV = lv;
            }
        }
    }

    return worldPV;
}

void XENADetectorConstruction::SetPhantomAngle(double theta) {
    if (fPhantomPVs.empty()) return;
    *fPhantomRot = G4RotationMatrix();
    fPhantomRot->rotateZ(theta);
    for (size_t i = 0; i < fPhantomPVs.size(); ++i) {
        fPhantomPVs[i]->SetRotation(fPhantomRot);
        fPhantomPVs[i]->SetTranslation((*fPhantomRot) * fPhantomCenters[i]);
    }
}
