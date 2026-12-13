#ifndef XENACONFIG_HH
#define XENACONFIG_HH

#include "globals.hh"
#include "G4SystemOfUnits.hh"
#include <vector>
#include "spectrum.hh"

enum XenaCat {
  CAT_PRIMARY = 0,
  CAT_SCATTER  = 1,
  CAT_BREMS    = 2,
  CAT_FLUOR    = 3,
  CAT_OTHER    = 4,
  XENA_NCAT    = 5
};

class G4LogicalVolume;

struct PhantomPart {
  G4String type{"box"};
  G4String name{"part"};
  G4String material{"G4_WATER"};
  G4double a{0}, b{0}, c{0};
  G4double x{0}, y{0}, z{0};
  G4double rotZ{0};
};

struct XenaConfig {
  G4double SDD{400 * mm}, SOD{300 * mm};
  G4int    detNu{96}, detNv{96};
  G4double detPitch{0.5 * mm}, detThick{3 * mm};
  G4String detMatName{"NaI"};
  G4double resPct{7.0};
  G4double resEref{662 * keV};
  G4bool   energyBlur{true};
  G4bool   photonCounting{true};
  G4bool   flatField{true};

  std::vector<G4double> binEdges{15., 40., 70., 110., 160.};

  G4double exposure{0.1 * s};
  G4double spotSigma{0.4 * mm};
  G4String sourceMode{"aimed"};
  G4double sourceConeDeg{0};
  G4long   nPerView{100000};
  G4long   nFlat{100000};
  G4long   seed{42};

  std::vector<G4double> views{};
  G4String outDir{"out"};
  G4String prefix{""};

  std::vector<PhantomPart> parts{};
  G4String gdmlPath{""};
  XenaSpectrum spectrum{};
  G4String worldMaterial{"G4_Galactic"};

  G4LogicalVolume* detLogical{nullptr};
  G4double curTheta{0};
  G4int    curViewIdx{0};
  G4bool   curFlat{false};
};

inline XenaConfig& CFG() { static XenaConfig cfg; return cfg; }

#endif
