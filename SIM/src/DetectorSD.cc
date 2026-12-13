#include "DetectorSD.hh"

#include "G4Gamma.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"

#include "ScoreEngine.hh"
#include "TrackInfo.hh"

G4bool XENADetectorSD::ProcessHits(G4Step* step, G4TouchableHistory*) {
    G4Track* track = step->GetTrack();
    auto* info = static_cast<XENATrackInfo*>(track->GetUserInformation());

    const bool isGamma = track->GetParticleDefinition() == G4Gamma::Gamma();
    const bool atEntry = step->GetPreStepPoint()->GetStepStatus() == fGeomBoundary;

    if (isGamma && info && !info->scored && atEntry) {
        const G4ThreeVector& pos = step->GetPreStepPoint()->GetPosition();
        double eTrue = step->GetPreStepPoint()->GetKineticEnergy() / keV;
        ScoreEngine::Instance().ScoreGamma(pos.y() / mm, pos.z() / mm, eTrue, info);
        info->scored = true;
    } else if (isGamma && info && info->scored) {
    }

    track->SetTrackStatus(fStopAndKill);
    return true;
}
