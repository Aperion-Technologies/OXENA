#include "construction.hh"
#include "xenaconfig.hh"
#include "sdetector.hh"
#include "G4NistManager.hh"
#include "G4Material.hh"
#include "G4Element.hh"
#include "G4Box.hh"
#include "G4Orb.hh"
#include "G4Tubs.hh"
#include "G4PVPlacement.hh"
#include "G4LogicalVolume.hh"
#include "G4PhysicalVolumeStore.hh"
#include "G4SDManager.hh"
#include "G4GDMLParser.hh"
#include "G4VoxelLimits.hh"
#include "G4AffineTransform.hh"
#include "G4UnitsTable.hh"
#include <cmath>

namespace {

G4Material* BuildMaterial(const G4String& nameIn) {
  G4NistManager* nm = G4NistManager::Instance();
  G4String name = nameIn;
  if (name == "G4_PMMA" || name == "PMMA") name = "G4_PLEXIGLASS";
  if (name == "NaI") {
    static G4Material* nai = nullptr;
    if (!nai) {
      nai = new G4Material("XENA_NaI", 3.67 * g / cm3, 2);
      nai->AddElement(nm->FindOrBuildElement(11), 1);
      nai->AddElement(nm->FindOrBuildElement(53), 1);
    }
    return nai;
  }
  G4Material* m = nm->FindOrBuildMaterial(name);
  if (!m) {
    G4cerr << "XENA: unknown material '" << name << "', using G4_WATER" << G4endl;
    m = nm->FindOrBuildMaterial("G4_WATER");
  }
  return m;
}

void CollectLogicals(G4LogicalVolume* log, std::vector<G4LogicalVolume*>& out) {
  if (!log) return;
  out.push_back(log);
  for (G4int i = 0; i < log->GetNoDaughters(); ++i)
    CollectLogicals(log->GetDaughter(i)->GetLogicalVolume(), out);
}

void CadTreeBounds(G4LogicalVolume* log, const G4RotationMatrix* rot,
                   const G4ThreeVector& off, G4double b[6], G4bool& have) {
  if (!log) return;
  G4Material* mat = log->GetMaterial();
  if (mat && mat->GetDensity() > 0.01 * g / cm3) {
    G4double x0, x1, y0, y1, z0, z1;
    G4VoxelLimits nl;
    G4AffineTransform id;
    auto* sol = log->GetSolid();
    sol->CalculateExtent(kXAxis, nl, id, x0, x1);
    sol->CalculateExtent(kYAxis, nl, id, y0, y1);
    sol->CalculateExtent(kZAxis, nl, id, z0, z1);
    for (G4int i = 0; i < 8; ++i) {
      G4ThreeVector c((i & 1) ? x1 : x0, (i & 2) ? y1 : y0, (i & 4) ? z1 : z0);
      G4ThreeVector w = off + (rot ? (*rot) * c : c);
      if (!have) {
        b[0] = b[2] = b[4] = +1e30;
        b[1] = b[3] = b[5] = -1e30;
        have = true;
      }
      b[0] = std::min(b[0], w.x()); b[1] = std::max(b[1], w.x());
      b[2] = std::min(b[2], w.y()); b[3] = std::max(b[3], w.y());
      b[4] = std::min(b[4], w.z()); b[5] = std::max(b[5], w.z());
    }
  }
  for (G4int i = 0; i < log->GetNoDaughters(); ++i) {
    G4VPhysicalVolume* d = log->GetDaughter(i);
    const G4RotationMatrix* dr = d->GetRotation();
    const G4ThreeVector& t = d->GetTranslation();
    G4ThreeVector newOff = off + (rot ? (*rot) * t : t);
    const G4RotationMatrix* newRot = nullptr;
    G4RotationMatrix R;
    if (rot && dr)      { R = (*rot) * (*dr); newRot = &R; }
    else if (rot)       { newRot = rot; }
    else if (dr)        { R = *dr; newRot = &R; }
    CadTreeBounds(d->GetLogicalVolume(), newRot, newOff, b, have);
  }
}

void PhantomBounds(G4double& Rxy, G4double& hz) {
  XenaConfig& c = CFG();
  Rxy = 0; hz = 0;
  for (const auto& p : c.parts) {
    G4double hx = p.a, hy = p.b, zhz = p.c;
    if (p.type == "sphere") hx = hy = zhz = p.a;
    if (p.type == "cyl")    { hx = hy = p.a; zhz = p.b; }
    if (p.type == "tube")   { hx = hy = p.b; zhz = p.c; }
    Rxy = std::max(Rxy, std::sqrt((std::abs(p.x) + hx) * (std::abs(p.x) + hx) +
                                  (std::abs(p.y) + hy) * (std::abs(p.y) + hy)));
    hz = std::max(hz, std::abs(p.z) + zhz);
  }
}

}

DetectorConstruction::DetectorConstruction() {}
DetectorConstruction::~DetectorConstruction() {}

G4VPhysicalVolume* DetectorConstruction::Construct() {
  XenaConfig& c = CFG();
  G4NistManager* nm = G4NistManager::Instance();

  if (c.parts.empty() && c.gdmlPath.empty()) {
    G4cout << "XENA: no phantom defined, using default step-wedge "
              "(PMMA 20mm | water 20mm | Al 20mm | Fe 5mm)" << G4endl;
    const G4double hy = 40 * mm, hz = 40 * mm;
    auto addBox = [&](const char* n, const char* m, G4double hx, G4double x) {
      PhantomPart p; p.type = "box"; p.name = n; p.material = m;
      p.a = hx / mm; p.b = hy / mm; p.c = hz / mm; p.x = x / mm;
      c.parts.push_back(p);
    };
    addBox("pmma",  "G4_PLEXIGLASS", 10 * mm, -30 * mm);
    addBox("water", "G4_WATER", 10 * mm, -10 * mm);
    addBox("alum",  "G4_Al",    10 * mm,  10 * mm);
    addBox("iron",  "G4_Fe",    2.5 * mm, 22.5 * mm);
  }

  G4double R = 0;
  G4double Rxy = 0, Hz = 0;
  PhantomBounds(Rxy, Hz);
  R = Rxy;

  G4VPhysicalVolume* cadWorld = nullptr;
  if (!c.gdmlPath.empty()) {
    G4cout << "XENA: importing CAD/GDML: " << c.gdmlPath << G4endl;
    G4GDMLParser parser;
    parser.Read(c.gdmlPath, false);
    cadWorld = parser.GetWorldVolume();
    if (!cadWorld) {
      G4cerr << "XENA: GDML read failed" << G4endl;
    } else {
      G4double b[6];
      G4bool have = false;
      CadTreeBounds(cadWorld->GetLogicalVolume(), nullptr, G4ThreeVector(), b, have);
      if (!have) {
        G4VoxelLimits nl;
        G4AffineTransform id;
        auto* sol = cadWorld->GetLogicalVolume()->GetSolid();
        sol->CalculateExtent(kXAxis, nl, id, b[0], b[1]);
        sol->CalculateExtent(kYAxis, nl, id, b[2], b[3]);
        sol->CalculateExtent(kZAxis, nl, id, b[4], b[5]);
      }
      const G4double xM = std::max(std::abs(b[0]), std::abs(b[1]));
      const G4double yM = std::max(std::abs(b[2]), std::abs(b[3]));
      R = Rxy = std::sqrt(xM * xM + yM * yM) + 2 * mm;
      Hz = std::max(std::abs(b[4]), std::abs(b[5])) + 2 * mm;
      G4cout << "XENA: CAD material bounding box "
             << (b[1] - b[0]) / mm << " x " << (b[3] - b[2]) / mm << " x "
             << (b[5] - b[4]) / mm << " mm -> hull cylinder R=" << R / mm
             << " mm, hz=" << Hz / mm << " mm" << G4endl;
    }
  }
  G4double detHalfY = 0.5 * c.detNu * c.detPitch;
  G4double detHalfZ = 0.5 * c.detNv * c.detPitch;

  G4double worldHX = c.SDD + R + 50 * mm;
  G4double worldHY = std::max(R, detHalfY) + 50 * mm;
  G4double worldHZ = std::max(R, detHalfZ) + 50 * mm;
  G4Material* worldMat = nullptr;
  if (c.worldMaterial == "air" || c.worldMaterial == "G4_AIR") {
    worldMat = nm->FindOrBuildMaterial("G4_AIR");
    G4cout << "XENA: world material = AIR (scatter/attenuation ON)" << G4endl;
  } else {
    worldMat = nm->FindOrBuildMaterial("G4_Galactic");
  }
  auto* worldSolid = new G4Box("world", worldHX, worldHY, worldHZ);
  auto* worldLog = new G4LogicalVolume(worldSolid, worldMat, "worldLog");
  auto* worldPhys = new G4PVPlacement(nullptr, G4ThreeVector(), worldLog,
                                      "world", nullptr, false, 0, false);

  auto* hullSolid = new G4Tubs("phantomHull", 0., Rxy, Hz, 0., 360. * deg);
  auto* hullLog = new G4LogicalVolume(hullSolid, worldMat, "phantomHullLog");
  fPhantomRot = new G4RotationMatrix();
  fHullPhys = new G4PVPlacement(fPhantomRot, G4ThreeVector(), hullLog,
                                "phantomHull", worldLog, false, 0, false);

  if (c.gdmlPath.empty()) {
    for (const auto& p : c.parts) {
      G4VSolid* solid = nullptr;
      if (p.type == "sphere") {
        solid = new G4Orb(p.name, p.a * mm);
      } else if (p.type == "cyl") {
        solid = new G4Tubs(p.name, 0., p.a * mm, p.b * mm, 0., 360. * deg);
      } else if (p.type == "tube") {
        solid = new G4Tubs(p.name, p.a * mm, p.b * mm, p.c * mm, 0., 360. * deg);
      } else {
        solid = new G4Box(p.name, p.a * mm, p.b * mm, p.c * mm);
      }
      auto* mat = BuildMaterial(p.material);
      auto* log = new G4LogicalVolume(solid, mat, p.name + "Log");
      G4RotationMatrix* rot = nullptr;
      if (p.rotZ != 0) { rot = new G4RotationMatrix(); rot->rotateZ(p.rotZ * deg); }
      new G4PVPlacement(rot, G4ThreeVector(p.x * mm, p.y * mm, p.z * mm), log,
                        p.name, hullLog, false, 0, true);
      fPartLogicals.push_back(log);
      fPartMaterials.push_back(mat);
    }
  } else if (cadWorld) {
    auto* gdmlLog = cadWorld->GetLogicalVolume();
    for (G4int i = 0; i < gdmlLog->GetNoDaughters(); ++i) {
      G4VPhysicalVolume* d = gdmlLog->GetDaughter(i);
      G4RotationMatrix* r2 = d->GetRotation() ? new G4RotationMatrix(*d->GetRotation()) : nullptr;
      new G4PVPlacement(r2, d->GetTranslation(), d->GetLogicalVolume(),
                        d->GetName() + "_cad", hullLog, false, 0, true);
      CollectLogicals(d->GetLogicalVolume(), fPartLogicals);
    }
    for (auto* l : fPartLogicals) fPartMaterials.push_back(l->GetMaterial());
    G4cout << "XENA: CAD placed, " << fPartLogicals.size()
           << " logical volumes" << G4endl;
  }

  auto* detSolid = new G4Box("detPanel", c.detThick * 0.5, detHalfY, detHalfZ);
  auto* detMat = BuildMaterial(c.detMatName);
  auto* detLog = new G4LogicalVolume(detSolid, detMat, "detPanelLog");
  G4double detCX = c.SDD - c.SOD;
  auto* detPhys = new G4PVPlacement(nullptr, G4ThreeVector(detCX, 0, 0), detLog,
                                    "detPanel", worldLog, false, 0, true);
  c.detLogical = detLog;

  const G4double detFront = detCX - 0.5 * c.detThick;
  if (Rxy + 1 * mm >= detFront) {
    G4cerr << "XENA: WARNING! Phantom radius " << Rxy / mm << " mm reaches the detector "
           << "front face at " << detFront / mm << " mm (SDD-SOD too small). "
           << "Increase SDD or reduce the object size!" << G4endl;
  }
  if (Rxy + 1 * mm >= c.SOD) {
    G4cerr << "XENA: WARNING! Source at -" << c.SOD / mm << " mm is INSIDE the object "
           << "(object radius " << Rxy / mm << " mm). Increase SOD!" << G4endl;
  }

  G4cout << "XENA: geometry built. SDD=" << c.SDD / mm << "mm SOD=" << c.SOD / mm
         << "mm, detector " << c.detNu << "x" << c.detNv << " @ "
         << c.detPitch / mm << "mm, " << c.detThick / mm << "mm "
         << c.detMatName << ", phantom R=" << R / mm << "mm" << G4endl;
  return worldPhys;
}

void DetectorConstruction::ConstructSDandField() {
  auto* sd = new DetectorSD();
  G4SDManager::GetSDMpointer()->AddNewDetector(sd);
  if (CFG().detLogical) CFG().detLogical->SetSensitiveDetector(sd);
}

void DetectorConstruction::SetViewRotation(G4double thetaDeg) {
  if (!fHullPhys || !fPhantomRot) return;
  *fPhantomRot = G4RotationMatrix();
  fPhantomRot->rotateZ(thetaDeg * deg);
  fHullPhys->SetRotation(fPhantomRot);
}

void DetectorConstruction::SetPhantomEnabled(G4bool on) {
  G4NistManager* nm = G4NistManager::Instance();
  auto* vacuum = nm->FindOrBuildMaterial("G4_Galactic");
  if (!on) {
    fPartMaterials.clear();
    for (auto* log : fPartLogicals) {
      fPartMaterials.push_back(log->GetMaterial());
      log->SetMaterial(vacuum);
    }
    G4cout << "XENA: phantom DISABLED (flat field)" << G4endl;
  } else {
    if (fPartMaterials.size() == fPartLogicals.size()) {
      for (size_t i = 0; i < fPartLogicals.size(); ++i)
        fPartLogicals[i]->SetMaterial(fPartMaterials[i]);
    }
    G4cout << "XENA: phantom enabled" << G4endl;
  }
}
