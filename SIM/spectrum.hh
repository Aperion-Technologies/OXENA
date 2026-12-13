#ifndef XENASPECTRUM_HH
#define XENASPECTRUM_HH

#include "globals.hh"
#include <vector>

class XenaSpectrum {
public:
  void Mono(G4double EkeV);
  G4bool LoadFile(const G4String& path);
  void Tube(G4double kVp, G4bool lines, G4double filterAl_mm = 2.5);

  G4double Sample() const;
  G4bool   Valid() const { return !fE.empty() && fWtot > 0; }
  G4String Describe() const;

private:
  std::vector<G4double> fE;
  std::vector<G4double> fCum;
  G4double fWtot{0};
};

#endif
