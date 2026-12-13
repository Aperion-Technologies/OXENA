#ifndef XENA_DETECTORSD_HH
#define XENA_DETECTORSD_HH

#include "G4VSensitiveDetector.hh"

class XENADetectorSD : public G4VSensitiveDetector {
public:
    explicit XENADetectorSD(const G4String& name) : G4VSensitiveDetector(name) {}

    G4bool ProcessHits(G4Step* step, G4TouchableHistory*) override;
};

#endif
