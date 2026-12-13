#ifndef ACTIONS_HH
#define ACTIONS_HH

#include "G4UserRunAction.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserActionInitialization.hh"

class G4Run;
class G4Event;

class RunAction : public G4UserRunAction {
public:
  void BeginOfRunAction(const G4Run* run) override;
  void EndOfRunAction(const G4Run* run) override;
};

class EventAction : public G4UserEventAction {
public:
  void EndOfEventAction(const G4Event* event) override;
private:
  G4int fHCID{-1};
};

class SteppingAction : public G4UserSteppingAction {
public:
  void UserSteppingAction(const G4Step* step) override;
};

class ActionInitialization : public G4VUserActionInitialization {
public:
  void BuildForMaster() const override;
  void Build() const override;
};

#endif
