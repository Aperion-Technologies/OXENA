#ifndef CONSTRUCTION_HH
#define CONSTRUCTION_HH

#include "globals.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4RotationMatrix.hh"
#include <vector>

class G4LogicalVolume;
class G4Material;
class G4VPhysicalVolume;

class DetectorConstruction : public G4VUserDetectorConstruction {
public:
  DetectorConstruction();
  ~DetectorConstruction() override;

  G4VPhysicalVolume* Construct() override;
  void ConstructSDandField() override;

  void SetViewRotation(G4double thetaDeg);
  void SetPhantomEnabled(G4bool on);

private:
  G4RotationMatrix* fPhantomRot{nullptr};
  G4VPhysicalVolume* fHullPhys{nullptr};
  std::vector<G4LogicalVolume*> fPartLogicals;
  std::vector<G4Material*> fPartMaterials;
};

#endif
