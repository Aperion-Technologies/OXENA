#include "physics.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4DecayPhysics.hh"
#include "G4SystemOfUnits.hh"

PhysicsList::PhysicsList() {
  SetVerboseLevel(0);
  RegisterPhysics(new G4EmStandardPhysics_option4());
  RegisterPhysics(new G4DecayPhysics());
}

PhysicsList::~PhysicsList() {}

void PhysicsList::SetCuts() {
  SetDefaultCutValue(0.05 * mm);
}
