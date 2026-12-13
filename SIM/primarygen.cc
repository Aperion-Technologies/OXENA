#include "primarygen.hh"
#include "xenaconfig.hh"
#include "G4ParticleGun.hh"
#include "G4Gamma.hh"
#include "G4Event.hh"
#include "Randomize.hh"
#include <cmath>

PrimaryGeneratorAction::PrimaryGeneratorAction() {
  fGun = new G4ParticleGun(G4Gamma::Gamma());
  fGun->SetNumberOfParticles(1);
}

PrimaryGeneratorAction::~PrimaryGeneratorAction() { delete fGun; }

void PrimaryGeneratorAction::GeneratePrimaries(G4Event* event) {
  const XenaConfig& c = CFG();

  const G4double xDet = (c.SDD - c.SOD) - 0.5 * c.detThick;
  const G4double hy = 0.5 * c.detNu * c.detPitch;
  const G4double hz = 0.5 * c.detNv * c.detPitch;

  G4double sy = 0, sz = 0;
  if (c.spotSigma > 0) {
    sy = G4RandGauss::shoot(0., c.spotSigma);
    sz = G4RandGauss::shoot(0., c.spotSigma);
  }
  G4ThreeVector src(-c.SOD, sy, sz);

  G4ThreeVector dir;
  if (c.sourceMode == "cone") {
    G4double half = c.sourceConeDeg * deg;
    if (c.sourceConeDeg <= 0) {
      const G4double diag = 1.05 * std::sqrt(hy * hy + hz * hz);
      half = std::atan2(diag, c.SDD);
    }
    const G4double cosMax = std::cos(half);
    const G4double cosT = G4RandFlat::shoot(cosMax, 1.0);
    const G4double sinT = std::sqrt(1.0 - cosT * cosT);
    const G4double phi = G4RandFlat::shoot(0., 2. * CLHEP::pi);
    dir = G4ThreeVector(cosT, sinT * std::cos(phi), sinT * std::sin(phi));
  } else {
    G4ThreeVector tgt(xDet, G4RandFlat::shoot(-hy, hy), G4RandFlat::shoot(-hz, hz));
    dir = (tgt - src).unit();
  }

  fGun->SetParticlePosition(src);
  fGun->SetParticleMomentumDirection(dir);
  fGun->SetParticleEnergy(CFG().spectrum.Sample() * keV);
  fGun->GeneratePrimaryVertex(event);
}
