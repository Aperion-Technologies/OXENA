#include "spectrum.hh"
#include "Randomize.hh"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cmath>

void XenaSpectrum::Mono(G4double EkeV) {
  fE.clear();
  fE.push_back(EkeV);
  fWtot = 1.0;
  fCum.assign(1, 1.0);
}

G4bool XenaSpectrum::LoadFile(const G4String& path) {
  std::ifstream in(path);
  if (!in) return false;
  fE.clear();
  std::vector<G4double> w;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    double e, ww;
    if (ss >> e >> ww) { fE.push_back(e); w.push_back(ww); }
  }
  if (fE.empty()) return false;
  fCum.resize(fE.size());
  double acc = 0;
  for (size_t i = 0; i < fE.size(); ++i) { acc += w[i]; fCum[i] = acc; }
  fWtot = acc;
  return Valid();
}

void XenaSpectrum::Tube(G4double kVp, G4bool lines, G4double filterAl_mm) {
  fE.clear();
  std::vector<G4double> w;
  const double dE = 1.0;
  const double E0 = 5.0;
  for (double e = E0; e < kVp; e += dE) {
    fE.push_back(e);
    double wi = (kVp - e) / e;
    if (filterAl_mm > 0) {
      static const double eTab[] = {10., 15., 20., 30., 40., 50., 60., 80., 100., 150.};
      static const double mTab[] = {26.23, 7.955, 3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018, 0.1704, 0.1378};
      double mu = 0;
      if (e <= eTab[0]) mu = mTab[0] * std::pow(e / eTab[0], -3.0);
      else if (e >= eTab[9]) mu = mTab[9];
      else {
        for (int i = 0; i < 9; ++i)
          if (e >= eTab[i] && e < eTab[i + 1]) {
            double t = (std::log(e) - std::log(eTab[i])) / (std::log(eTab[i + 1]) - std::log(eTab[i]));
            mu = std::exp(std::log(mTab[i]) + t * (std::log(mTab[i + 1]) - std::log(mTab[i])));
            break;
          }
      }
      wi *= std::exp(-mu * 2.699 * filterAl_mm / 10.0);
    }
    w.push_back(wi);
  }
  if (lines && kVp > 69.5) {
    double wc = 0;
    for (double x : w) wc += x;
    fE.push_back(59.32); w.push_back(0.18 * wc);
    fE.push_back(67.24); w.push_back(0.06 * wc);
  }
  fCum.resize(fE.size());
  double acc = 0;
  for (size_t i = 0; i < fE.size(); ++i) { acc += w[i]; fCum[i] = acc; }
  fWtot = acc;
}

G4double XenaSpectrum::Sample() const {
  if (!Valid()) return 100.0;
  double r = G4UniformRand() * fWtot;
  auto it = std::lower_bound(fCum.begin(), fCum.end(), r);
  size_t i = (size_t)(it - fCum.begin());
  if (i >= fE.size()) i = fE.size() - 1;
  return fE[i];
}

G4String XenaSpectrum::Describe() const {
  if (!Valid()) return "invalid";
  double mean = 0;
  for (size_t i = 0; i < fE.size(); ++i)
    mean += fE[i] * (fCum[i] - (i ? fCum[i - 1] : 0.0));
  mean /= fWtot;
  std::ostringstream os;
  os << fE.size() << " points, E=[" << fE.front() << "," << fE.back()
     << "] keV, mean=" << mean << " keV";
  return os.str();
}
