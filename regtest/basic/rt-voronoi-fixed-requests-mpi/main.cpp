#include "plumed/wrapper/Plumed.h"
#include "mpi-test.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>

namespace {
using Row=std::array<double,19>;
std::vector<Row> trajectory(MPI_Comm comm) {
  int rank=0,size=0;
  MPI_Comm_rank(comm,&rank);
  MPI_Comm_size(comm,&size);
  PLMD::Plumed p;
  p.cmd("setMPIComm",&comm);
  p.cmd("setRealPrecision",int(sizeof(double)));
  p.cmd("setNatoms",6);
  p.cmd("setTimestep",0.001);
  p.cmd("setLogFile","/dev/null");
  p.cmd("init");
  p.cmd("readInputLine","v: VORONOI_POSITION CENTERS=1,2 ASSIGNED=3-6 KAPPA=5 REFERENCE=1.7 AXIS=X ORIGIN=0.1 NOPBC NLIST NL_CUTOFF=2 NL_SKIN=0.2 NL_STRIDE=3 BACKEND=CPU");
  p.cmd("readInputLine","r: VORONOI_ROLE CENTERS=1,2 ASSIGNED=3,4 ANCHORS=5,6 SWITCH={RATIONAL R_0=1 NN=6 MM=12} COMPLEMENT=0,1 KAPPA=3 REFERENCE=.4,.8 POWER=2 NOPBC BACKEND=CPU");
  p.cmd("readInputLine","b: RESTRAINT ARG=v,r AT=0.3,.2 KAPPA=2,3 STRIDE=2");
  std::vector<Row> rows;
  for(int step=0; step<8; ++step) {
    std::vector<int> ids;
    for(int i=0; i<6; ++i) {
      if((i+step/2)%size==rank) {
        ids.push_back(i);
      }
    }
    if(step%3) {
      std::reverse(ids.begin(),ids.end());
    }
    std::vector<double> x(3*ids.size()),f(x.size()),m(ids.size(),1.0);
    const std::array<double,6> coord{{0,1.3,0.24,0.83,1.16,0.48}};
    for(unsigned i=0; i<ids.size(); ++i) {
      x[3*i]=coord[ids[i]]+0.002*step*ids[i];
      x[3*i+1]=0.07*ids[i];
    }
    std::array<double,9> box{{5,0,0,0,5,0,0,0,5}},vir{};
    p.cmd("setStep",step);
    p.cmd("setAtomsNlocal",static_cast<int>(ids.size()));
    p.cmd("setAtomsGatindex",ids.data());
    p.cmd("setPositions",x.data());
    p.cmd("setMasses",m.data());
    p.cmd("setBox",box.data());
    p.cmd("setForces",f.data());
    p.cmd("setVirial",vir.data());
    p.cmd("calc");
    Row r{};
    p.cmd("getBias",&r[0]);
    for(unsigned i=0; i<ids.size(); ++i) {
      for(unsigned j=0; j<3; ++j) {
        r[1+3*ids[i]+j]=f[3*i+j];
      }
    }
    MPI_Allreduce(MPI_IN_PLACE,r.data()+1,18,MPI_DOUBLE,MPI_SUM,comm);
    rows.push_back(r);
  }
  return rows;
}
int runRank(MPI_Comm world,int,char**) {
  const auto expected=trajectory(MPI_COMM_SELF);
  const auto actual=trajectory(world);
  int ok=std::isfinite(expected[0][0]) && expected[0][0]>0.0;
  for(unsigned i=0; i<expected.size(); ++i) {
    for(unsigned j=0; j<expected[i].size(); ++j) {
      ok=ok && std::abs(actual[i][j]-expected[i][j])<1e-11;
    }
  }
  MPI_Allreduce(MPI_IN_PLACE,&ok,1,MPI_INT,MPI_MIN,world);
  int rank=0;
  MPI_Comm_rank(world,&rank);
  if(rank==0) {
    std::ofstream("output")<<(ok?"PASS":"FAIL")<<" fixed Voronoi requests across changes of atom ownership and order\n";
  }
  return ok ? 0 : 1;
}
}
int main(int argc,char** argv) {
  return PLMD::mpi_test::run(argc,argv,2,runRank);
}
