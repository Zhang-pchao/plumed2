#include "plumed/wrapper/Plumed.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Result {
  double value=0;
  std::vector<double> forces;
  std::array<double,9> virial{};
};

Result evaluate(const std::vector<double>& positions, const std::string& options) {
  PLMD::Plumed p;
  int natoms=positions.size()/3, step=0;
  double dt=0.001;
  std::array<double,9> box{{20,0,0,0,20,0,0,0,20}};
  std::vector<double> masses(natoms,1.0);
  Result result;
  result.forces.resize(positions.size());
  p.cmd("setNatoms",&natoms);
  p.cmd("setTimestep",&dt);
  p.cmd("init");
  const bool useCuda=std::getenv("PLUMED_TEST_VORONOI_CUDA")!=nullptr;
  if(useCuda) {
    p.cmd("readInputLine","LOAD MODULE=gpu_voronoi");
  }
  const std::string backend=useCuda ? "CUDA" : "CPU";
  p.cmd("readInputLine",("v: VORONOI_DISTANCE BACKEND="+backend+" KAPPA=3 "+options).c_str());
  p.cmd("readInputLine","b: BIASVALUE ARG=v");
  p.cmd("setStep",&step);
  p.cmd("setPositions",positions.data());
  p.cmd("setBox",box.data());
  p.cmd("setMasses",masses.data());
  p.cmd("setForces",result.forces.data());
  p.cmd("setVirial",result.virial.data());
  p.cmd("calc");
  p.cmd("getBias",&result.value);
  return result;
}

void near(double a, double b, double tolerance) {
  if(!(std::abs(a-b)<=tolerance)) {
    throw std::runtime_error("distance reduction mismatch");
  }
}

void checkDipoleImages() {
  const std::string pool="KSV CENTERS=1-4 ASSIGNED=5-8 GROUP1=1-4 REFERENCE=0,0,2,2 REDUCTION=DIPOLE";
  // Also probe representable displacements close enough to be rounded
  // onto the image face by an offset-based fractional reduction.
  const double close=std::ldexp(1.,-44);
  const std::array<double,4> offsets{{-1.e-8,-close,close,1.e-8}};
  for(const double offset: offsets) {
    const double x=15.+offset;
    const std::vector<double> positions{x,7,7, 2.8,7,7, 5,7,7, 7.2,7,7,
                                        x,7.1,7, 2.8,7.1,7, 5,7.1,7, 7.2,7.1,7};
    for(const bool periodic: {
          true,false
        }) {
      const Result result=evaluate(positions,periodic ? pool : pool+" NOPBC");
      // Only the first center changes image. Its hydrogen remains fully assigned.
      const double moment=5.6+offset-(periodic && offset>0 ? 20. : 0.);
      const double norm=std::hypot(moment,1.e-6);
      near(result.value,norm-1.e-6,1.e-11);
      near(result.forces[0]+result.forces[12],-moment/norm,1.e-11);
      near(result.virial[0],moment*moment/norm,1.e-10);
    }
  }

  // Centers 1 and 5 share one hydrogen. Only center 1 changes image, so
  // the moment jumps by half a box even with integer reference occupancies.
  const std::string shared="KSV CENTERS=1-5 ASSIGNED=6-9 GROUP1=1-5 REFERENCE=0,0,2,2,0 REDUCTION=DIPOLE";
  const double crossing=14.569933725;
  const std::array<double,2> shifts{{-1.e-5,1.e-5}};
  for(const double shift: shifts) {
    const double x=crossing+shift;
    const Result result=evaluate({x,7,7, 2.8,7,7, 5,7,7, 7.2,7,7, x+2.4,7,7,
                                  x+1.2,7.1,7, 2.8,7.1,7, 5,7.1,7, 7.2,7.1,7},shared);
    const double moment=x-(shift<0 ? 18.2 : 28.2);
    const double norm=std::hypot(moment,1.e-6);
    near(result.value,norm-1.e-6,1.e-10);
    near(result.forces[0]+result.forces[12]+result.forces[15],-moment/norm,1.e-10);
  }

  // The |q|-weighted circular reference of two antipodal defects is undefined.
  const std::string pair="KSV CENTERS=1,2 ASSIGNED=3,4 GROUP1=1,2 REFERENCE=0,2 REDUCTION=DIPOLE";
  for(const double offset: {
        -1.e-6,1.e-6
        }) {
    const double x=11.+offset;
    const Result result=evaluate({1,2,2, x,2,2, 1,2.1,2, x,2.1,2},pair);
    near(result.value,std::hypot(10.-std::abs(offset),1.e-6)-1.e-6,1.e-10);
    near(result.forces[3]+result.forces[9],std::copysign(1.,offset),1.e-10);
  }
  try {
    evaluate({1,2,2, 11,2,2, 1,2.1,2, 11,2.1,2},pair);
  } catch(const std::exception& error) {
    if(std::string(error.what()).find("circular charge center is degenerate")!=std::string::npos) {
      return;
    }
    throw;
  }
  throw std::runtime_error("periodic dipole accepted a degenerate circular reference");
}

void checkDipoleRegularizer() {
  const std::vector<double> positions{1,2,2, 5,2,2, 1,2.1,2, 5,2.1,2};
  const std::string pool="KSV CENTERS=1,2 ASSIGNED=3,4 GROUP1=1,2 REDUCTION=DIPOLE ";
  const std::array<std::string,2> boundaries{{"","NOPBC "}};
  for(const auto& boundary: boundaries) {
    const Result zero=evaluate(positions,pool+boundary+"REFERENCE=1,1 DIPOLE_EPS=1e-200");
    near(zero.value,0.,0.);
    for(const double force: zero.forces) {
      near(force,0.,0.);
    }
    for(const double component: zero.virial) {
      near(component,0.,0.);
    }
    // At large epsilon the leading term is |D|^2 / (2 epsilon).
    const Result large=evaluate(positions,pool+boundary+"REFERENCE=0,2 DIPOLE_EPS=1e200");
    near(large.value*1.e200,8.,1.e-12);
    near(large.forces[3]*1.e200,-4.,1.e-12);
    near(large.virial[0]*1.e200,16.,1.e-12);
  }
}

void checkPeriodicDistances() {
  const std::string pool="KSV CENTERS=1,2 ASSIGNED=3,4 GROUP1=1,2 REFERENCE=0,2 REDUCTION=";
  const std::vector<double> pair{1,2,2, 6,2,2, 1,2.1,2, 6,2.1,2};
  const double pi=std::acos(-1.);
  for(const std::string mode: {
        "CHORD_PAIR CHORD_EPS=","FOURIER FOURIER_EPS="
      }) {
    // A single opposite pair has the same axial chord in both reductions.
    for(const std::string eps: {
          "1e200","1e308"
        }) {
      const Result large=evaluate(pair,pool+mode+eps);
      const double scale=std::stod(eps);
      near(large.value*scale,100./(pi*pi),1.e-11);
      near(large.forces[3]*scale,-10./pi,1.e-11);
      near(large.virial[0]*scale,200./(pi*pi),1.e-11);
    }
    // Use exactly representable unit occupancies for the zero Fourier
    // mode. Two coincident Entmax sites share the hydrogens, exercising
    // the zero chord with nonzero opposite defects.
    const Result zero=mode.find("FOURIER")==0 ?
                      evaluate(pair,"KSV CENTERS=1,2 ASSIGNED=3,4 GROUP1=1,2 REFERENCE=1 REDUCTION="+mode+"1e-200") :
                      evaluate({1,2,2, 1,2,2, 1,2.1,2, 1,2.2,2},pool+mode+"1e-200");
    near(zero.value,0.,0.);
    for(const double force: zero.forces) {
      near(force,0.,0.);
    }
    for(const double component: zero.virial) {
      near(component,0.,0.);
    }
  }
  // No interactions survive across the groups even though GROUP1 has two defects.
  for(const std::string mode: {
        "SPARSE_PAIR","CHORD_PAIR"
      }) {
    const Result empty=evaluate({1,2,2, 6,2,2, 9,2,2, 1,2.1,2, 6,2.1,2, 9,2.1,2},
                                "KSV CENTERS=1-3 ASSIGNED=4-6 GROUP1=1,2 GROUP2=3 REFERENCE=0,2,1 REDUCTION="+mode);
    near(empty.value,0.,0.);
    for(const double force: empty.forces) {
      near(force,0.,0.);
    }
  }
}

// Atom 7 has n equidistant owners, while atom 8 belongs to center 6.
// The two x-directed scores have opposite slopes, so dp_1/dx_7=3/sqrt(n).
void checkEqualCompetitors() {
  const std::string options="KSV NOPBC CENTERS=1-6 ASSIGNED=7,8 GROUP1=1 GROUP2=6 REFERENCE=0 REDUCTION=PAIR";
  for(unsigned n=2; n<=5; ++n) {
    std::vector<double> x{1,0,0, -1,0,0, 0,1,0, 0,-1,0, 0,0,1, 5,0,0, 0,0,0, 5,0.1,0};
    // Move all other competitors beyond the exact support threshold.
    for(unsigned i=3*n; i<15; ++i) {
      x[i]*=2;
    }
    const auto result=evaluate(x,options);
    const double force=12./std::sqrt(double(n));
    near(result.value,-4./n,1.e-11);
    near(result.forces[18],force,1.e-11);
    // The MD interface returns the strain derivative of the applied bias.
    near(result.virial[0],force*(1.-2./n)-4./n,1.e-11);
  }
}

int main() {
  checkEqualCompetitors();
  checkPeriodicDistances();
  checkDipoleImages();
  checkDipoleRegularizer();
  const std::string pair=" CENTERS=1-3 ASSIGNED=4,5 REFERENCE=1,0,0 GROUP1=1 GROUP2=3 ";
  for(const std::string options: {
        "KSV","ASSIGNMENT=ENTMAX15"
      }) {
    for(const double offset: {
          -1.e-9,1.e-9,1.e-7
          }) {
      // On the shared side, the dominant weight can round to one while dq/dx is nonzero.
      std::vector<double> x{1,2,2, 3,2,2, 8,2,2, 2-1./3+offset,2,2, 8.25,2,2};
      const Result full=evaluate(x,options+pair+"REDUCTION=PAIR");
      const Result sparse=evaluate(x,options+pair+"REDUCTION=SPARSE_PAIR");
      if(offset>0 && !(std::abs(full.forces[9])>1.e-8)) {
        throw std::runtime_error("lost the reference force on a shared hydrogen");
      }
      // For this cross group the assigned-atom derivative differs only by
      // the chosen distance kernel, including at rounded unit occupancy.
      const Result chord=evaluate(x,options+pair+"REDUCTION=CHORD_PAIR");
      const double pi=std::acos(-1.0);
      const double arc=20.0*std::sin(7.0*pi/20.0)/pi;
      const double chordDistance=std::hypot(arc,0.01)-0.01;
      near(chord.forces[9],full.forces[9]*chordDistance/7.0,1.e-13);
      // With one extra negative defect the pool is neutral. The shared
      // hydrogen still feels both phase sensitivities when q[0] rounds to zero.
      // Use the PAIR force as an independent measure of the assignment slope.
      auto neutral=x;
      neutral.insert(neutral.begin()+9, {12,2,2});
      const Result wave=evaluate(neutral,options+" CENTERS=1-4 ASSIGNED=5,6 REFERENCE=1,0,0,1 "
                                 "GROUP1=4,2,3,1 REDUCTION=FOURIER");
      const double scale=10./pi;
      const double angle=pi/10.;
      const double projection=std::cos(7.*angle)-std::cos(11.*angle)
                              -std::cos(5.*angle)+std::cos(9.*angle);
      const double norm=std::hypot(2.*scale*std::sin(2.*angle),0.01);
      near(wave.forces[12],-full.forces[9]*scale*scale*projection/(7.*norm),1.e-13);
      near(sparse.value,full.value,1.e-13);
      for(unsigned i=0; i<x.size(); ++i) {
        near(sparse.forces[i],full.forces[i],1.e-13);
      }
      for(unsigned i=0; i<9; ++i) {
        near(sparse.virial[i],full.virial[i],1.e-13);
      }
    }
  }

  // All coordinates are dyadic so adding the large common shift is exact.
  const std::vector<double> compact{1,2,1, 2.75,2.25,1.25, 3,3.5,1.75, 4.125,2.625,1.875,
                                    1.625,2.125,1.25, 2.25,2.25,1.25, 3.375,2.875,1.5,
                                    3.75,2.5,1.75, 2.5,2.75,1.5};
  auto shifted=compact;
  for(unsigned i=0; i<shifted.size(); ++i) {
    shifted[i]+=(i%3==1 ? -1. : 1.)*std::ldexp(1.,32);
  }
  for(const std::string assignment: {
        "ASSIGNMENT=SOFTMAX","KSV"
      }) {
    for(const std::string reduction: {
          "DIPOLE","DIPOLE NOPBC","FOURIER","CHORD_PAIR"
        }) {
      const auto options=assignment+" CENTERS=1-4 ASSIGNED=5-9 GROUP1=1-4 REFERENCE=1,2,1,1 REDUCTION="+reduction;
      const Result base=evaluate(compact,options);
      const Result moved=evaluate(shifted,options);
      near(base.value,moved.value,1.e-12);
      for(unsigned i=0; i<shifted.size(); ++i) {
        near(base.forces[i],moved.forces[i],1.e-12);
      }
      for(unsigned i=0; i<9; ++i) {
        near(base.virial[i],moved.virial[i],1.e-12);
      }
    }
  }

  const auto tiny=evaluate({1,2,2, 3,2,2, 1,2.2,2, 3,2.2,2},
                           "KSV NOPBC CENTERS=1,2 ASSIGNED=3,4 GROUP1=1,2 "
                           "REFERENCE=0.99999999997089617,1.00000000002910383 REDUCTION=DIPOLE DIPOLE_EPS=1");
  near(tiny.value,std::ldexp(1.,-69),1.e-32);

  const std::string pool="KSV CENTERS=1-4 ASSIGNED=5-8 GROUP1=1-4 REFERENCE=0,2,2,0 REDUCTION=";
  std::array<double,2> chord{};
  for(unsigned frame=0; frame<2; ++frame) {
    const double right=7.+2.*frame;
    std::vector<double> x{5,5,5, right,5,5, 5,12,5, right,12,5,
                          5,5,5.15, right,5,5.15, 5,12,5.15, right,12,5.15};
    const auto fourier=evaluate(x,pool+"FOURIER");
    near(fourier.value,0.,1.e-25);
    for(double force: fourier.forces) {
      near(force,0.,1.e-12);
    }
    chord[frame]=evaluate(x,pool+"CHORD_PAIR").value;
  }
  if(!(chord[1]-chord[0]>1.)) {
    throw std::runtime_error("chord pair lost the change in separation");
  }
  std::ofstream("output")<<"PASS support boundaries and distance reductions\n";
}
