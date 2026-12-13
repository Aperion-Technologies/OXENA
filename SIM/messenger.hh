#ifndef MESSENGER_HH
#define MESSENGER_HH

#include "G4UImessenger.hh"
#include <vector>

class G4UIdirectory;
class G4UIcommand;
class G4UIcmdWithAString;
class G4UIcmdWithAnInteger;
class G4UIcmdWithABool;
class G4UIcmdWithADouble;
class G4UIcmdWithADoubleAndUnit;
class DetectorConstruction;

class XenaMessenger : public G4UImessenger {
public:
  XenaMessenger(DetectorConstruction* det);
  ~XenaMessenger() override;
  void SetNewValue(G4UIcommand* cmd, G4String value) override;

private:
  void DoScan();
  std::vector<G4double> ParseDoubles(const G4String& csv) const;

  DetectorConstruction* fDet{nullptr};
  G4UIdirectory* fDir{nullptr};
  G4UIcmdWithAString*        cOutDir, *cPrefix, *cBins, *cSpecFile, *cViewsAngles, *cAddBox, *cAddSphere, *cAddCyl, *cAddTube, *cGdml, *cWorld;
  G4UIcmdWithADoubleAndUnit* cSDD, *cSOD, *cPitch, *cThick, *cResRef, *cMono, *cSpot, *cExposure;
  G4UIcmdWithADouble*        cConeDeg;
  G4UIcmdWithAString*        cSrcMode;
  G4UIcmdWithADouble*        cResolution;
  G4UIcmdWithAnInteger*      cNPerView, *cNFlat, *cSeed;
  G4UIcmdWithABool*          cBlur, *cPhotonCounting, *cFlatField;
  G4UIcommand*               cPixels, *cKVp, *cViewsEven, *cMat, *cScan, *cPrint;
};

#endif
