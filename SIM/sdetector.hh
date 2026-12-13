#ifndef SDETECTOR_HH
#define SDETECTOR_HH

#include "globals.hh"
#include "G4VSensitiveDetector.hh"
#include "G4THitsCollection.hh"
#include "xenaconfig.hh"
#include <vector>

class G4Step;
class G4HCofThisEvent;

class PixelHit : public G4VHit {
public:
  PixelHit() = default;
  PixelHit(G4int uu, G4int vv) : u(uu), v(vv) {}
  G4int u{0}, v{0};
  G4double edep[XENA_NCAT] = {0.};
  void Print() override;
};

class DetectorSD : public G4VSensitiveDetector {
public:
  DetectorSD(const G4String& sdName = "xenaDetector",
             const G4String& hcName = "pixels");
  ~DetectorSD() override;

  void Initialize(G4HCofThisEvent* hce) override;
  G4bool ProcessHits(G4Step* step, G4TouchableHistory*) override;

private:
  G4THitsCollection<PixelHit>* fHC{nullptr};
  G4int fHCID{-1};
  std::vector<PixelHit*> fMap;
};

#endif
