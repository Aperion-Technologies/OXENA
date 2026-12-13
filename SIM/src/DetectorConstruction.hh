#ifndef XENA_DETECTORCONSTRUCTION_HH
#define XENA_DETECTORCONSTRUCTION_HH

#include <string>
#include <vector>

#include "G4PVPlacement.hh"
#include "G4RotationMatrix.hh"
#include "G4ThreeVector.hh"
#include "G4VUserDetectorConstruction.hh"

#include "XenaConfig.hh"

class G4LogicalVolume;
class G4Material;
class G4NistManager;

class XENADetectorConstruction : public G4VUserDetectorConstruction {
public:
    XENADetectorConstruction(const xena::Config& cfg, bool flatMode);
    ~XENADetectorConstruction() override = default;

    G4VPhysicalVolume* Construct() override;

    void SetPhantomAngle(double thetaRad);

    G4LogicalVolume* GetDetectorLV() const { return fDetLV; }
    const G4LogicalVolume* GetPhantomLV() const { return fPhantomLV; }

private:
    G4Material* BuildMaterial(const xena::MaterialDef& md);
    void PlaceDetector(G4LogicalVolume* worldLV);
    void PlacePhantom(G4LogicalVolume* worldLV);

    xena::Config fCfg;
    bool fFlatMode;
    G4NistManager* fNist = nullptr;
    G4LogicalVolume* fDetLV = nullptr;
    G4LogicalVolume* fPhantomLV = nullptr;
    std::vector<G4PVPlacement*> fPhantomPVs;
    std::vector<G4ThreeVector> fPhantomCenters;
    G4RotationMatrix* fPhantomRot = nullptr;
};

#endif
