
//========================================================================================
// AthenaPK - a performance portable block structured AMR MHD code
// Copyright (c) 2021-2023, Athena Parthenon Collaboration. All rights reserved.
// Licensed under the 3-Clause License (the "LICENSE")
//========================================================================================
//! \file smooth_alfven_2d.cpp
//! \brief Problem generator for the circular polarized Alfven wave test.
//!
//! REFERENCE: 
//! https://www.astro.princeton.edu/~jstone/Athena/tests/cp-alfven-wave/cp-alfven.html
//========================================================================================

#include <iomanip>   // For std::setprecision

// Parthenon headers
#include "mesh/mesh.hpp"
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

// AthenaPK headers
#include "../main.hpp"

namespace smooth_alfven_2d {
using namespace parthenon::driver::prelude;

void ProblemGenerator(MeshBlock *pmb, ParameterInput *pin) {
  IndexRange ib = pmb->cellbounds.GetBoundsI(IndexDomain::interior);
  IndexRange jb = pmb->cellbounds.GetBoundsJ(IndexDomain::interior);
  IndexRange kb = pmb->cellbounds.GetBoundsK(IndexDomain::interior);

  int nghost = pin->GetOrAddInteger("parthenon/mesh", "nghost", 2);

  int il, iu, jl, ju, kl, ku;
  il = ib.s - nghost, iu = ib.e + nghost;
  jl = jb.s - nghost, ju = jb.e + nghost;
  kl = kb.s, ku = kb.e;

  auto &mbd = pmb->meshblock_data.Get();
  auto &u = mbd->Get("cons").data;
  Real gamma = pin->GetReal("hydro", "gamma");
  
  Real gm1 =  gamma - 1.0;

  Real theta  = 0.463647609000806;
  Real ctheta = std::cos(theta);
  Real stheta = std::sin(theta);
  Real ttheta = std::tan(theta);

  Real d0 = 1.0;
  Real p0 = 0.1;
  Real v0 = 0.1;
  Real B0 = 1.0;

  Real two_pi = 6.28318530717958647692528676655900576839433879875021164194988918461563281257;

  auto &coords = pmb->coords;

  pmb->par_for(
      "ProblemGenerator: Orszag-Tang", kl, ku, jl, ju, il, iu,
      KOKKOS_LAMBDA(const int k, const int j, const int i) {

        Real xtmp = coords.Xc<1>(i) * ctheta + coords.Xc<2>(j) * stheta;

        Real vex = 0.0;
        Real vey = v0 * std::sin(two_pi * xtmp);
        Real vez = v0 * std::cos(two_pi * xtmp);

        Real Bx = B0;
        Real By = vey;
        Real Bz = vez;
        

        u(IDN, k, j, i) = d0;

        u(IM1, k, j, i) = d0 * (vex*ctheta - vey*stheta);
        u(IM2, k, j, i) = d0 * (vex*stheta + vey*ctheta); 
        u(IM3, k, j, i) = d0 * vez;

        u(IB1, k, j, i) = Bx*ctheta - By*stheta;
        u(IB2, k, j, i) = Bx*stheta + By*ctheta; 
        u(IB3, k, j, i) = Bz;

        u(IEN, k, j, i) = p0 / gm1 + 0.5 * d0 * (vex * vex + vey * vey + vez * vez) + 0.5 * (Bx * Bx + By * By + Bz * Bz);

        u(IA3, k, j, i) = (0.1 / two_pi) * std::cos(two_pi*xtmp) + B0*coords.Xc<2>(j)*ctheta - B0*coords.Xc<1>(i)*stheta; 

      });
  
}
} // namespace smooth_alfven_2d
