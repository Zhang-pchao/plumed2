/* +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
   Copyright (c) 2012-2023 The plumed team
   (see the PEOPLE file at the root of the distribution for a list of names)

   See http://www.plumed.org for more information.

   This file is part of plumed, version 2.

   plumed is free software: you can redistribute it and/or modify
   it under the terms of the GNU Lesser General Public License as published by
   the Free Software Foundation, either version 3 of the License, or
   (at your option) any later version.

   plumed is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU Lesser General Public License for more details.

   You should have received a copy of the GNU Lesser General Public License
   along with plumed.  If not, see <http://www.gnu.org/licenses/>.
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ */
#include "Bias.h"
#include "core/ActionRegister.h"
#include "tools/IFile.h"
#include "tools/Tools.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace PLMD {
namespace bias {

//+PLUMEDOC BIAS TGES
/*
Apply a frozen one- or two-dimensional tropical geometry enhanced sampling field.

The companion Python target builder in scripts/tges constructs the field from
a free-energy estimate, accessible mesh facets and a resistance minimization.
It writes cubic B-spline coefficients in the active PLUMED energy and CV units.
At each step TGES evaluates the same spline for energy and analytic derivatives.
An immutable field identifies a frozen production ensemble. Use REWEIGHT_BIAS
with this action's bias component to obtain its log weights.

The first line of FILE is `TGES 1 D`. For each of the D arguments, one line
specifies `argument lower upper number_of_coefficients periodic_flag`. Headers
must follow ARG order. A periodic axis has N points on [lower,upper). A finite
axis has N points including both endpoints. Each subsequent line contains one
coefficient, with the last dimension varying fastest. Periodic axes wrap.
Finite axes use mirror coefficients at the endpoints and constant normal
extension outside. Physical walls, when desired, are separate actions.

```plumed
#SETTINGS INPUTFILES=regtest/basic/rt-tges-field/field.dat
d: DISTANCE ATOMS=1,2
t: TGES ARG=d FILE=field.dat
lw: REWEIGHT_BIAS ARG=t.bias TEMP=300
PRINT ARG=d,t.bias,lw FILE=COLVAR
```
*/
//+ENDPLUMEDOC

class TropicalGeometry : public Bias {
  struct Axis {
    double lo, hi, inverseStep;
    int count;
    bool periodic;
  };
  struct Stencil {
    std::array<std::size_t,4> index{};
    std::array<double,4> value{}, derivative{};
  };

  std::vector<Axis> axes_;
  std::vector<double> coefficients_;
  static Stencil stencil(const Axis&, double);
public:
  explicit TropicalGeometry(const ActionOptions&);
  static void registerKeywords(Keywords&);
  void calculate() override;
};

PLUMED_REGISTER_ACTION(TropicalGeometry,"TGES")

void TropicalGeometry::registerKeywords(Keywords& keys) {
  Bias::registerKeywords(keys);
  if(!keys.exists("ARG")) {
    keys.use("ARG");
  }
  keys.add("compulsory","FILE","versioned frozen TGES spline coefficient file in the units of this simulation");
}

TropicalGeometry::TropicalGeometry(const ActionOptions& ao):
  PLUMED_BIAS_INIT(ao) {
  std::string filename;
  parse("FILE",filename);
  checkRead();
  const unsigned dim=getNumberOfArguments();
  if(dim<1 || dim>2) {
    error("TGES requires one or two scalar CVs");
  }
  IFile file;
  file.link(*this);
  file.open(filename);
  std::string line, tag, extra;
  file.getline(line);
  std::istringstream header(line);
  int version=0;
  unsigned fileDim=0;
  if(!(header>>tag>>version>>fileDim) || tag!="TGES" || version!=1 || fileDim!=dim || (header>>extra)) {
    error("expected TGES 1 followed by the number of arguments in "+filename);
  }
  std::size_t total=1;
  for(unsigned i=0; i<dim; ++i) {
    file.getline(line);
    std::istringstream row(line);
    std::string name;
    Axis axis{};
    int periodic=-1;
    if(!(row>>name>>axis.lo>>axis.hi>>axis.count>>periodic) || (row>>extra)
        || axis.count<4 || (periodic!=0 && periodic!=1)
        || !std::isfinite(axis.lo) || !std::isfinite(axis.hi) || !(axis.hi>axis.lo)) {
      error("invalid axis line in "+filename);
    }
    axis.periodic=periodic==1;
    const auto* arg=getPntrToArgument(i);
    if(name!=arg->getName() || arg->isPeriodic()!=axis.periodic) {
      error("argument name or periodicity differs from the field axis "+name);
    }
    if(axis.periodic) {
      std::string low,high;
      double a=0,b=0;
      arg->getDomain(low,high);
      Tools::convert(low,a);
      Tools::convert(high,b);
      const double tol=1e-9*std::max(1.0,axis.hi-axis.lo);
      if(std::abs(a-axis.lo)>tol || std::abs(b-axis.hi)>tol) {
        error("periodic domain differs from the field axis "+name);
      }
    }
    axis.inverseStep=(axis.periodic ? axis.count : axis.count-1)/(axis.hi-axis.lo);
    if(!std::isfinite(axis.inverseStep) || axis.inverseStep<=0
        || total>std::numeric_limits<std::size_t>::max()/static_cast<std::size_t>(axis.count)) {
      error("invalid field extent in "+filename);
    }
    total*=static_cast<std::size_t>(axis.count);
    axes_.push_back(axis);
  }
  while(file.getline(line)) {
    std::istringstream row(line);
    row>>std::ws;
    if(row.eof()) {
      continue;
    }
    double coeff=0;
    if(!(row>>coeff) || (row>>extra) || !std::isfinite(coeff) || coefficients_.size()>=total) {
      error("invalid or excess spline coefficient in "+filename);
    }
    coefficients_.push_back(coeff);
  }
  if(coefficients_.size()!=total) {
    error("incomplete spline coefficient table in "+filename);
  }
  log.printf("  frozen TGES field %s with %zu coefficients\n",filename.c_str(),total);
}

TropicalGeometry::Stencil TropicalGeometry::stencil(const Axis& axis, double s) {
  const long long n=axis.count;
  double u=(s-axis.lo)*axis.inverseStep;
  const bool outside=!axis.periodic && (s<=axis.lo || s>=axis.hi);
  if(axis.periodic) {
    u=std::fmod(u,static_cast<double>(n));
    if(u<0) {
      u+=n;
    }
  } else {
    u=std::max(0.0,std::min(static_cast<double>(n-1),u));
  }
  const long long base=static_cast<long long>(std::floor(u));
  const double t=u-base, h=1.0-t, t2=t*t, t3=t2*t;
  Stencil out;
  out.value={h*h*h/6.0,(3*t3-6*t2+4)/6.0,(-3*t3+3*t2+3*t+1)/6.0,t3/6.0};
  out.derivative={-0.5*h*h,1.5*t2-2*t,-1.5*t2+t+0.5,0.5*t2};
  for(int k=0; k<4; ++k) {
    long long j=base+k-1;
    if(axis.periodic) {
      j=(j%n+n)%n;
    } else if(j<0) {
      j=-j;
    } else if(j>=n) {
      j=2*(n-1)-j;
    }
    out.index[k]=static_cast<std::size_t>(j);
    out.derivative[k]*=outside ? 0.0 : axis.inverseStep;
  }
  return out;
}

void TropicalGeometry::calculate() {
  std::array<Stencil,2> weights;
  weights[1].value[0]=1.0;
  for(unsigned i=0; i<axes_.size(); ++i) {
    const double s=getArgument(i);
    if(!std::isfinite(s)) {
      error("nonfinite collective variable");
    }
    weights[i]=stencil(axes_[i],s);
  }
  const auto& x=weights[0];
  const auto& y=weights[1];
  const bool two=axes_.size()==2;
  const std::size_t ny=two ? static_cast<std::size_t>(axes_[1].count) : 1;
  double energy=0, dx=0, dy=0;
  for(unsigned i=0; i<4; ++i) {
    for(unsigned j=0; j<(two ? 4u : 1u); ++j) {
      const double c=coefficients_[x.index[i]*ny+y.index[j]];
      energy+=c*x.value[i]*y.value[j];
      dx+=c*x.derivative[i]*y.value[j];
      dy+=c*x.value[i]*y.derivative[j];
    }
  }
  setBias(energy);
  setOutputForce(0,-dx);
  if(two) {
    setOutputForce(1,-dy);
  }
}

}
}
