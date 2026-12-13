#ifndef PRIMARYGEN_HH
#define PRIMARYGEN_HH

#include "G4VUserPrimaryGeneratorAction.hh"
#include "spectrum.hh"

class G4ParticleGun;
class G4Event;

class PrimaryGeneratorAction : public G4VUserPrimaryGeneratorAction {
public:
  PrimaryGeneratorAction();
  ~PrimaryGeneratorAction() override;
  void GeneratePrimaries(G4Event* event) override;

private:
  G4ParticleGun* fGun{nullptr};
};

#endif
