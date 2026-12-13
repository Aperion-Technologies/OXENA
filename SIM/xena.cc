#include <iostream>
#include "G4RunManagerFactory.hh"
#include "G4RunManager.hh"
#include "G4UImanager.hh"
#include "G4VisManager.hh"
#include "G4VisExecutive.hh"
#include "G4UIExecutive.hh"
#include "construction.hh"
#include "physics.hh"
#include "actions.hh"
#include "messenger.hh"

int main(int argc, char** argv) {
  G4RunManager* runManager = G4RunManagerFactory::CreateRunManager();

  auto* detector = new DetectorConstruction();
  runManager->SetUserInitialization(detector);
  runManager->SetUserInitialization(new PhysicsList());
  runManager->SetUserInitialization(new ActionInitialization());
  new XenaMessenger(detector);

  G4VisManager* visManager = new G4VisExecutive();
  visManager->Initialize();

  G4UImanager* ui = G4UImanager::GetUIpointer();
  ui->ApplyCommand("/control/verbose 1");

  if (argc > 1) {
    G4String macro = argv[1];
    for (int i = 2; i < argc; ++i) {
      macro += " ";
      macro += argv[i];
    }
    ui->ApplyCommand("/control/execute " + macro);
  } else {
    G4cout << "XENA Geant4 X-ray CT simulation\n"
           << "usage: xena <macro.mac>\n"
           << "       (see run_scan.sh / tools/make_macro.py to generate macros)\n";
  }

  G4UIExecutive* uiExec = new G4UIExecutive(argc, argv);
  uiExec->SessionStart();
  delete uiExec;

  delete visManager;
  delete runManager;
  return 0;
}
