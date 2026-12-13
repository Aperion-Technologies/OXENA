#ifndef XENA_PHYSICSLIST_HH
#define XENA_PHYSICSLIST_HH

#include "G4DecayPhysics.hh"
#include "G4EmLivermorePhysics.hh"
#include "G4SystemOfUnits.hh"
#include "G4VModularPhysicsList.hh"

class XENAPhysicsList : public G4VModularPhysicsList {
public:
    XENAPhysicsList() {
        SetVerboseLevel(0);
        SetDefaultCutValue(0.1 * mm);
        RegisterPhysics(new G4EmLivermorePhysics());
        RegisterPhysics(new G4DecayPhysics());
    }
};

#endif
