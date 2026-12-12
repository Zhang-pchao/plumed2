#include "plumed/wrapper/Plumed.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Sample {
  PLMD::Plumed p;
  std::vector<double> x{1,1,1,3.5,1.2,1,2.1,3.3,1.4,1.1,2.2,3.4,
        2.2,1.1,1.05,.9,1.7,1.2,3.1,1.9,1.1,3.9,.8,1.3,
        2,3,2.2,1.6,3.8,1.2,1.3,2.3,2.6,.8,2.8,3.7};
  std::vector<double> f=std::vector<double>(36),mass=std::vector<double>(12,1);
  std::array<double,9> box{{9,0,0,0,10,0,0,0,11}},virial{};
  double value=0;
  Sample(const std::string& options,const std::string& groups,unsigned id,const std::string& extra="",bool position=false) {
    int precision=8,n=12;
    double dt=.001;
    p.cmd("setRealPrecision",&precision);
    p.cmd("setNatoms",&n);
    p.cmd("setTimestep",&dt);
    p.cmd("setLogFile",("chord-"+std::to_string(id)+".log").c_str());
    p.cmd("init");
    const std::string deck=std::string("c: ")+(position ? "VORONOI_POSITION" : "VORONOI_DISTANCE")+" CENTERS=1,2,3,4 ASSIGNED=5,6,7,8,9,10,11,12 REFERENCE=2 BACKEND=CPU "+(position ? "" : "REDUCTION=CHORD_PAIR ")+options+" "+groups+" "+extra;
    p.cmd("readInputLine",deck.c_str());
    p.cmd("readInputLine","b: BIASVALUE ARG=c");
    long rank=-1;
    p.cmd("getDataRank c",&rank);
    p.cmd("setMemoryForData c",&value);
  }
  void calc() {
    int step=5;
    std::fill(f.begin(),f.end(),0);
    virial.fill(0);
    p.cmd("setStep",&step);
    p.cmd("setPositions",x.data());
    p.cmd("setMasses",mass.data());
    p.cmd("setBox",box.data());
    p.cmd("setForces",f.data());
    p.cmd("setVirial",virial.data());
    p.cmd("prepareCalc");
    p.cmd("performCalcNoUpdate");
  }
};

int main() {
  unsigned id=0;
  double fd=0,vd=0,periodic=0,certificate=0;
  for(const std::string mode: {
        "KAPPA=3","SCORE=GAUSSIAN SIGMA=0.5","KAPPA=3 ASSIGNMENT=ENTMAX15"
      }) {
    for(const std::string groups: {
          "GROUP1=1,2,3,4","GROUP1=1,2 GROUP2=3,4"
        }) {
      Sample a(mode,groups,id++);
      a.box= {{9,.7,.2,.3,10,.4,.1,.2,11}};
      a.calc();
      const auto x=a.x,f=a.f;
      const auto box=a.box,v=a.virial;
      const double original=a.value,h=1e-6;
      for(unsigned k=0; k<x.size(); ++k) {
        a.x=x;
        a.x[k]+=h;
        a.calc();
        const double plus=a.value;
        a.x[k]-=2*h;
        a.calc();
        fd=std::max(fd,std::fabs(f[k]+(plus-a.value)/(2*h)));
      }
      for(unsigned i=0; i<3; ++i)
        for(unsigned j=0; j<3; ++j) {
          double val[2];
          for(unsigned side=0; side<2; ++side) {
            a.x=x;
            a.box=box;
            const double e=side==0 ? h : -h;
            for(unsigned atom=0; atom<12; ++atom) {
              a.x[3*atom+j]+=e*x[3*atom+i];
            }
            for(unsigned row=0; row<3; ++row) {
              a.box[3*row+j]+=e*box[3*row+i];
            }
            a.calc();
            val[side]=a.value;
          }
          vd=std::max(vd,std::fabs(v[3*i+j]-(val[0]-val[1])/(2*h)));
        }
      a.x=x;
      a.box=box;
      for(unsigned atom=0; atom<12; ++atom)
        for(unsigned axis=0; axis<3; ++axis) {
          a.x[3*atom+axis]+=.37;
          for(unsigned row=0; row<3; ++row) {
            a.x[3*atom+axis]+=(int((atom+row)%3)-1)*box[3*row+axis];
          }
        }
      a.calc();
      periodic=std::max(periodic,std::fabs(a.value-original));
      for(unsigned k=0; k<x.size(); ++k) {
        periodic=std::max(periodic,std::fabs(f[k]-a.f[k]));
      }
    }
  }
  for(const std::string groups: {
        "GROUP1=1,2,3,4","GROUP1=1,2 GROUP2=3,4"
      }) {
    Sample full("KAPPA=3 ASSIGNMENT=ENTMAX15",groups,id++);
    Sample cert("KAPPA=3 ASSIGNMENT=ENTMAX15 CERTIFIED CERTIFICATE_SKIN=0.08 CERTIFICATE_RADIUS=3",groups,id++);
    const auto start=full.x;
    for(unsigned t=0; t<24; ++t) {
      full.x=start;
      for(unsigned k=0; k<start.size(); ++k) {
        full.x[k]+=.1*std::sin(.3*t+.8*k);
      }
      if(t==8) {
        full.x[12]+=2;
      }
      if(t>16) {
        full.box[0]=9.1;
      }
      cert.x=full.x;
      cert.box=full.box;
      full.calc();
      cert.calc();
      certificate=std::max(certificate,std::fabs(full.value-cert.value));
      for(unsigned k=0; k<start.size(); ++k) {
        certificate=std::max(certificate,std::fabs(full.f[k]-cert.f[k]));
      }
      for(unsigned k=0; k<9; ++k) {
        certificate=std::max(certificate,std::fabs(full.virial[k]-cert.virial[k]));
      }
    }
  }
  // Shared assignment extensions must preserve the original fixed-plane position API.
  for(const std::string mode: {
        "KAPPA=3", "SCORE=GAUSSIAN SIGMA=0.5", "KAPPA=3 ASSIGNMENT=ENTMAX15 CERTIFIED CERTIFICATE_SKIN=0.08 CERTIFICATE_RADIUS=3"
      }) {
    for(const std::string selection: {
          "AXIS=X ORIGIN=0.35", "AXIS=Y ORIGIN=-0.7 SIGN=POSITIVE NORMALIZE", "AXIS=Z ORIGIN=1.2 SIGN=NEGATIVE NORMALIZE ABSOLUTE", "AXIS=X ORIGIN=0.2 SELECT=1,3 NORMALIZE"
        }) {
      Sample a(mode,selection,id++,"",true);
      a.calc();
      const auto x=a.x,f=a.f;
      const auto box=a.box,v=a.virial;
      const double h=1e-6;
      for(unsigned k=0; k<x.size(); ++k) {
        a.x=x;
        a.x[k]+=h;
        a.calc();
        const double plus=a.value;
        a.x[k]-=2*h;
        a.calc();
        fd=std::max(fd,std::fabs(f[k]+(plus-a.value)/(2*h)));
      }
      for(unsigned axis=0; axis<3; ++axis) {
        double values[2];
        for(unsigned side=0; side<2; ++side) {
          a.x=x;
          a.box=box;
          const double strain=side==0 ? h : -h;
          for(unsigned atom=0; atom<12; ++atom) {
            a.x[3*atom+axis]+=strain*x[3*atom+axis];
          }
          a.box[3*axis+axis]*=1+strain;
          a.calc();
          values[side]=a.value;
        }
        vd=std::max(vd,std::fabs(v[3*axis+axis]-(values[0]-values[1])/(2*h)));
      }
    }
  }
  unsigned rejected=0;
  for(const auto& extra: {
        "CHORD_EPS=-1","NOPBC"
      }) {
    try {
      Sample bad("KAPPA=3","GROUP1=1,2,3,4",id++,extra);
    } catch(const std::exception& e) {
      const std::string message=e.what();
      if(message.find("CHORD_EPS must")!=std::string::npos || message.find("requires PBC")!=std::string::npos) {
        ++rejected;
      }
    }
  }
  std::ofstream metrics("metrics");
  metrics<<fd<<" "<<vd<<" "<<periodic<<" "<<certificate<<"\n";
  if(fd>2e-6 || vd>2e-6 || periodic>2e-9 || certificate>2e-9 || rejected!=2) {
    throw std::runtime_error("chord regression failed");
  }
  std::ofstream out("output");
  out<<"PASS periodic chord groups, atom/cell derivatives and certificates\n";
}
