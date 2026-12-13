#include "actions.hh"
#include "scorestore.hh"
#include "xenaconfig.hh"
#include "sdetector.hh"
#include "primarygen.hh"
#include "G4Run.hh"
#include "G4Event.hh"
#include "G4Step.hh"
#include "G4StepPoint.hh"
#include "G4Track.hh"
#include "G4Gamma.hh"
#include "G4VProcess.hh"
#include "G4SDManager.hh"
#include "G4Threading.hh"
#include "G4StepStatus.hh"


void RunAction::BeginOfRunAction(const G4Run*) {
  if (!G4Threading::IsWorkerThread()) ScoreStore::ResetGlobal();
  ScoreStore::ResetTLS();
}

void RunAction::EndOfRunAction(const G4Run*) {
  ScoreStore::MergeTLS();
  if (!G4Threading::IsWorkerThread()) ScoreStore::WriteCurrent();
}


void EventAction::EndOfEventAction(const G4Event* event) {
  ScoreStore::AddEvent();

  G4HCofThisEvent* hce = event->GetHCofThisEvent();
  if (!hce) return;
  if (fHCID < 0)
    fHCID = G4SDManager::GetSDMpointer()->GetCollectionID("xenaDetector/pixels");
  if (fHCID < 0) return;
  auto* hc = static_cast<G4THitsCollection<PixelHit>*>(hce->GetHC(fHCID));
  if (!hc) return;

  const G4bool blur = CFG().energyBlur;
  for (size_t i = 0; i < hc->entries(); ++i) {
    PixelHit* h = (*hc)[i];
    if (!h) continue;

    G4double Etot = 0;
    for (G4int c2 = 0; c2 < XENA_NCAT; ++c2) Etot += h->edep[c2];

    if (Etot > 0) {
      G4int b = blur ? ScoreStore::BinIndexBlur(Etot) : ScoreStore::BinIndex(Etot);
      if (b >= 0) ScoreStore::AddCounts(b, h->u, h->v);
    }
    for (G4int c2 = 0; c2 < XENA_NCAT; ++c2) {
      if (h->edep[c2] <= 0) continue;
      G4int b = blur ? ScoreStore::BinIndexBlur(h->edep[c2])
                     : ScoreStore::BinIndex(h->edep[c2]);
      if (b >= 0) ScoreStore::AddCatCounts(c2, b, h->u, h->v);
      ScoreStore::AddEdep(c2, h->u, h->v, h->edep[c2]);
    }
  }
}


void SteppingAction::UserSteppingAction(const G4Step* step) {
  const G4Track* track = step->GetTrack();
  const G4bool isGamma = (track->GetParticleDefinition() == G4Gamma::Gamma());
  auto* info = XenaEnsureInfo(track);

  const G4LogicalVolume* curVol =
      track->GetVolume() ? track->GetVolume()->GetLogicalVolume() : nullptr;
  const G4bool inDetector = (curVol == CFG().detLogical);

  if (isGamma && info->cat == CAT_PRIMARY && !inDetector) {
    const G4VProcess* proc = step->GetPostStepPoint()->GetProcessDefinedStep();
    if (proc) {
      const G4String& nm = proc->GetProcessName();
      std::string low(nm);
      for (auto& ch : low) ch = (char)std::tolower((unsigned char)ch);
      if (low.find("compt") != std::string::npos ||
          low.find("rayl") != std::string::npos)
        info->cat = CAT_SCATTER;
    }
  }

  const auto* secs = step->GetSecondaryInCurrentStep();
  if (secs && !secs->empty()) {
    for (const G4Track* sec : *secs) {
      if (!sec || sec->GetUserInformation()) continue;
      G4int cat = XenaClassifySecondary(sec, info);
      if (inDetector && (cat == CAT_FLUOR || cat == CAT_OTHER)) cat = info->cat;
      sec->SetUserInformation(new XenaTrackInfo(cat));
    }
  }

  if (CFG().photonCounting && isGamma && !info->idealCounted) {
    const G4StepPoint* pre = step->GetPreStepPoint();
    if (pre->GetStepStatus() == fGeomBoundary && pre->GetPhysicalVolume() &&
        pre->GetPhysicalVolume()->GetLogicalVolume() == CFG().detLogical) {
      G4int u = 0, v = 0;
      if (ScoreStore::DetectorUV(pre->GetPosition(), u, v)) {
        G4int b = ScoreStore::BinIndex(pre->GetKineticEnergy() / keV);
        if (b >= 0) ScoreStore::AddIdeal(info->cat, b, u, v);
        info->idealCounted = true;
      }
    }
  }
}


void ActionInitialization::BuildForMaster() const {
  SetUserAction(new RunAction());
}

void ActionInitialization::Build() const {
  SetUserAction(new PrimaryGeneratorAction());
  SetUserAction(new RunAction());
  SetUserAction(new EventAction());
  SetUserAction(new SteppingAction());
}
