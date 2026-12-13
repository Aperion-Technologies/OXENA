#ifndef XENA_ACTIONS_HH
#define XENA_ACTIONS_HH

#include "G4Gamma.hh"
#include "G4Run.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4UserRunAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VPhysicalVolume.hh"
#include "G4VProcess.hh"

#include "ScoreEngine.hh"
#include "TrackInfo.hh"

class XENAStackingAction : public G4UserStackingAction {
public:
    G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* track) override {
        if (track->GetParticleDefinition() == G4Gamma::Gamma()) {
            auto* info = new XENATrackInfo();
            if (track->GetParentID() == 0) {
                info->creator = "primary";
            } else {
                const G4VProcess* cp = track->GetCreatorProcess();
                const G4String n = cp ? cp->GetProcessName() : "";
                if (n.contains("Brem")) info->creator = "brems";
                else if (n.contains("Deexcit") || n.contains("Fluo") ||
                         n.contains("Auger") || n.contains("PIXE"))
                    info->creator = "fluo";
                else if (n.contains("annihil")) info->creator = "annih";
                else info->creator = "other";
            }
            track->SetUserInformation(info);
        }
        return fUrgent;
    }
};

class XENASteppingAction : public G4UserSteppingAction {
public:
    void UserSteppingAction(const G4Step* step) override {
        G4Track* track = step->GetTrack();
        if (track->GetParticleDefinition() != G4Gamma::Gamma()) return;
        auto* info = static_cast<XENATrackInfo*>(track->GetUserInformation());
        if (!info) return;
        const G4VProcess* proc = step->GetPostStepPoint()->GetProcessDefinedStep();
        if (!proc) return;
        const G4String& n = proc->GetProcessName();
        if (n != "compt" && n != "Rayl") return;
        const G4VPhysicalVolume* pv = step->GetPostStepPoint()->GetPhysicalVolume();
        bool inObj = pv && pv->GetName().contains("phantom");
        if (n == "compt") {
            info->n_compton++;
            if (inObj) info->n_compton_obj++;
        } else {
            info->n_rayleigh++;
            if (inObj) info->n_rayleigh_obj++;
        }
    }
};

class XENARunAction : public G4UserRunAction {
public:
    void BeginOfRunAction(const G4Run*) override { ScoreEngine::Instance().BeginRun(); }
    void EndOfRunAction(const G4Run* run) override {
        ScoreEngine::Instance().EndRun(run->GetNumberOfEvent());
    }
};

#endif
