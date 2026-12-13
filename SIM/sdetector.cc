#include "sdetector.hh"
#include "scorestore.hh"
#include "xenaconfig.hh"
#include "G4Step.hh"
#include "G4HCofThisEvent.hh"
#include "G4SDManager.hh"
#include "G4UnitsTable.hh"
#include <cmath>

void PixelHit::Print() {
  G4cout << "  pixel(" << u << "," << v << ")";
  for (G4int c = 0; c < XENA_NCAT; ++c) G4cout << " " << edep[c] << "keV";
  G4cout << G4endl;
}

DetectorSD::DetectorSD(const G4String& sdName, const G4String& hcName)
    : G4VSensitiveDetector(sdName), fHC(nullptr) {
  collectionName.insert(hcName);
}

DetectorSD::~DetectorSD() {}

void DetectorSD::Initialize(G4HCofThisEvent* hce) {
  fHC = new G4THitsCollection<PixelHit>(SensitiveDetectorName, *(collectionName.begin()));
  if (fHCID < 0)
    fHCID = G4SDManager::GetSDMpointer()->GetCollectionID(fHC->GetName());
  hce->AddHitsCollection(fHCID, fHC);
  fMap.assign((size_t)CFG().detNu * CFG().detNv, nullptr);
}

G4bool DetectorSD::ProcessHits(G4Step* step, G4TouchableHistory*) {
  G4double edep = step->GetTotalEnergyDeposit();
  if (edep <= 0) return true;

  G4int u = 0, v = 0;
  if (!ScoreStore::DetectorUV(step->GetPostStepPoint()->GetPosition(), u, v)) {
    if (!ScoreStore::DetectorUV(step->GetPreStepPoint()->GetPosition(), u, v))
      return true;
  }

  auto* info = XenaEnsureInfo(step->GetTrack());
  const G4int cat = (info && info->cat >= 0 && info->cat < XENA_NCAT) ? info->cat : CAT_OTHER;

  const size_t idx = (size_t)u * CFG().detNv + v;
  PixelHit* hit = fMap[idx];
  if (!hit) {
    hit = new PixelHit(u, v);
    fHC->insert(hit);
    fMap[idx] = hit;
  }
  hit->edep[cat] += edep / keV;
  return true;
}
