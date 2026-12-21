//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file mhd_weno3.hpp
//  \brief Lax-Friedrichs flux splitting for hydrodynamics
//
// Computes 1D Fluxes using a Finite Difference Lax-Friedrichs Flux Vector Splitting method
// Following Procedure 2.10 from the following paper:
// "Essentially Non-Oscillatory and Weighted Essentially Non-Oscillatory Schemes for Hyperbolic Conservation Laws"
// By: Chi-Wang Shu
// https://www3.nd.edu/~zxu2/acms60790S13/Shu-WENO-notes.pdf


#ifndef MHD_WENO3_HPP_
#define MHD_WENO3_HPP_

// C headers

// C++ headers
#include <algorithm> // max(), min()
#include <cmath>     // sqrt()
#include <iomanip>   // For std::setprecision

// Athena headers
#include "../../main.hpp"

#include "weno_recon.hpp"

using parthenon::ParArray4D;
using parthenon::Real;

//----------------------------------------------------------------------------------------
//! \fn void MHD::LaxFriedrichsFlux
//  \brief The Lax-Friedrichs Flux Vector Splitting solver for magnetohydrodynamics (adiabatic)

template <>
struct Reconstruct<Fluid::mhd, Reconstruction::weno3> {
  static KOKKOS_INLINE_FUNCTION void
  Solve(parthenon::team_mbr_t const &member, const int k, const int j, const int il,
        const int iu, const int ivx, const parthenon::VariablePack<Real> &q,
        VariableFluxPack<Real> &cons, const AdiabaticMHDEOS &eos) {

    const int ivy = IV1 + ((ivx - IV1) + 1) % 3;
    const int ivz = IV1 + ((ivx - IV1) + 2) % 3;
    const int iBx = ivx - 1 + NHYDRO;
    const int iBy = ivy - 1 + NHYDRO;
    const int iBz = ivz - 1 + NHYDRO;

    constexpr int NMHD = 8;

    const auto gamma = eos.GetGamma();
    const auto gm1 = gamma - 1.0;
    const auto igm1 = 1.0 / gm1;
    
    parthenon::par_for_inner(member, il, iu, [&](const int i) {
   
      Real q0[NMHD], q1[NMHD], q2[NMHD], q3[NMHD];
      Real f0[NMHD], f1[NMHD], f2[NMHD], f3[NMHD];
      Real fp0[NMHD], fp1[NMHD], fp2[NMHD], fp3[NMHD];
      Real fm0[NMHD], fm1[NMHD], fm2[NMHD], fm3[NMHD];
      Real weno_sum[NMHD];

      //--- Step 0.  Load states into local variables:
        
      if (ivx == IV1){
        q0[IDN] = cons(IDN, k, j, i - 2);
        q0[IM1] = cons(ivx, k, j, i - 2);
        q0[IM2] = cons(ivy, k, j, i - 2);
        q0[IM3] = cons(ivz, k, j, i - 2);
        q0[IEN] = cons(IEN, k, j, i - 2);
        q0[IB1] = cons(iBx, k, j, i - 2);
        q0[IB2] = cons(iBy, k, j, i - 2);
        q0[IB3] = cons(iBz, k, j, i - 2);

        q1[IDN] = cons(IDN, k, j, i - 1);
        q1[IM1] = cons(ivx, k, j, i - 1);
        q1[IM2] = cons(ivy, k, j, i - 1);
        q1[IM3] = cons(ivz, k, j, i - 1);
        q1[IEN] = cons(IEN, k, j, i - 1);
        q1[IB1] = cons(iBx, k, j, i - 1);
        q1[IB2] = cons(iBy, k, j, i - 1);
        q1[IB3] = cons(iBz, k, j, i - 1);

        q2[IDN] = cons(IDN, k, j, i);
        q2[IM1] = cons(ivx, k, j, i);
        q2[IM2] = cons(ivy, k, j, i);
        q2[IM3] = cons(ivz, k, j, i);
        q2[IEN] = cons(IEN, k, j, i);
        q2[IB1] = cons(iBx, k, j, i);
        q2[IB2] = cons(iBy, k, j, i);
        q2[IB3] = cons(iBz, k, j, i);

        q3[IDN] = cons(IDN, k, j, i + 1);
        q3[IM1] = cons(ivx, k, j, i + 1);
        q3[IM2] = cons(ivy, k, j, i + 1);
        q3[IM3] = cons(ivz, k, j, i + 1);
        q3[IEN] = cons(IEN, k, j, i + 1);
        q3[IB1] = cons(iBx, k, j, i + 1);
        q3[IB2] = cons(iBy, k, j, i + 1);
        q3[IB3] = cons(iBz, k, j, i + 1);
      }
        
      if (ivx == IV2){
        q0[IDN] = cons(IDN, k, j - 2, i);
        q0[IM1] = cons(ivx, k, j - 2, i);
        q0[IM2] = cons(ivy, k, j - 2, i);
        q0[IM3] = cons(ivz, k, j - 2, i);
        q0[IEN] = cons(IEN, k, j - 2, i);
        q0[IB1] = cons(iBx, k, j - 2, i);
        q0[IB2] = cons(iBy, k, j - 2, i);
        q0[IB3] = cons(iBz, k, j - 2, i); 

        q1[IDN] = cons(IDN, k, j - 1, i);
        q1[IM1] = cons(ivx, k, j - 1, i);
        q1[IM2] = cons(ivy, k, j - 1, i);
        q1[IM3] = cons(ivz, k, j - 1, i);
        q1[IEN] = cons(IEN, k, j - 1, i);
        q1[IB1] = cons(iBx, k, j - 1, i);
        q1[IB2] = cons(iBy, k, j - 1, i);
        q1[IB3] = cons(iBz, k, j - 1, i);

        q2[IDN] = cons(IDN, k, j, i);
        q2[IM1] = cons(ivx, k, j, i);
        q2[IM2] = cons(ivy, k, j, i);
        q2[IM3] = cons(ivz, k, j, i);
        q2[IEN] = cons(IEN, k, j, i);
        q2[IB1] = cons(iBx, k, j, i);
        q2[IB2] = cons(iBy, k, j, i);
        q2[IB3] = cons(iBz, k, j, i);

        q3[IDN] = cons(IDN, k, j + 1, i);
        q3[IM1] = cons(ivx, k, j + 1, i);
        q3[IM2] = cons(ivy, k, j + 1, i);
        q3[IM3] = cons(ivz, k, j + 1, i);
        q3[IEN] = cons(IEN, k, j + 1, i);
        q3[IB1] = cons(iBx, k, j + 1, i);
        q3[IB2] = cons(iBy, k, j + 1, i);
        q3[IB3] = cons(iBz, k, j + 1, i);
      }

      if (ivx == IV3){
        q0[IDN] = cons(IDN, k - 2, j, i);
        q0[IM1] = cons(ivx, k - 2, j, i);
        q0[IM2] = cons(ivy, k - 2, j, i);
        q0[IM3] = cons(ivz, k - 2, j, i);
        q0[IEN] = cons(IEN, k - 2, j, i);
        q0[IB1] = cons(iBx, k - 2, j, i);
        q0[IB2] = cons(iBy, k - 2, j, i);
        q0[IB3] = cons(iBz, k - 2, j, i);

        q1[IDN] = cons(IDN, k - 1, j, i);
        q1[IM1] = cons(ivx, k - 1, j, i);
        q1[IM2] = cons(ivy, k - 1, j, i);
        q1[IM3] = cons(ivz, k - 1, j, i);
        q1[IEN] = cons(IEN, k - 1, j, i);
        q1[IB1] = cons(iBx, k - 1, j, i);
        q1[IB2] = cons(iBy, k - 1, j, i);
        q1[IB3] = cons(iBz, k - 1, j, i);

        q2[IDN] = cons(IDN, k, j, i);
        q2[IM1] = cons(ivx, k, j, i);
        q2[IM2] = cons(ivy, k, j, i);
        q2[IM3] = cons(ivz, k, j, i);
        q2[IEN] = cons(IEN, k, j, i);
        q2[IB1] = cons(iBx, k, j, i);
        q2[IB2] = cons(iBy, k, j, i);
        q2[IB3] = cons(iBz, k, j, i);

        q3[IDN] = cons(IDN, k + 1, j, i);
        q3[IM1] = cons(ivx, k + 1, j, i);
        q3[IM2] = cons(ivy, k + 1, j, i);
        q3[IM3] = cons(ivz, k + 1, j, i);
        q3[IEN] = cons(IEN, k + 1, j, i);
        q3[IB1] = cons(iBx, k + 1, j, i);
        q3[IB2] = cons(iBy, k + 1, j, i);
        q3[IB3] = cons(iBz, k + 1, j, i);
      }

      //--- Step 1.  Compute the physical flux at each grid point:

      //--- f0 ---
      Real irho0 = 1.0 / q0[IDN];
      Real vex0 = q0[IM1] * irho0;
      Real vey0 = q0[IM2] * irho0;
      Real vez0 = q0[IM3] * irho0;
      Real Bnm0 = q0[IB1] * q0[IB1] + q0[IB2] * q0[IB2] + q0[IB3] * q0[IB3];
      Real vnm0 = vex0 * vex0 + vey0 * vey0 + vez0 * vez0;
      Real pre0 = (gm1) * (q0[IEN] - 0.5*(q0[IDN]*vnm0 + Bnm0));

      f0[IDN] = q0[IM1];
      f0[IM1] = q0[IM1] * vex0 + pre0 + 0.5 * Bnm0 - q0[IB1] * q0[IB1];
      f0[IM2] = q0[IM1] * vey0 - q0[IB1] * q0[IB2];
      f0[IM3] = q0[IM1] * vez0 - q0[IB1] * q0[IB3];
      f0[IEN] = vex0 * (q0[IEN] + pre0 + 0.5 * Bnm0) - q0[IB1] * (vex0 * q0[IB1] + vey0 * q0[IB2] + vez0 * q0[IB3]);
      f0[IB1] = 0.0;
      f0[IB2] = vex0 * q0[IB2] - vey0 * q0[IB1];
      f0[IB3] = vex0 * q0[IB3] - vez0 * q0[IB1];

      //--- f1 ---
      Real irho1 = 1.0 / q1[IDN];
      Real vex1 = q1[IM1] * irho1;
      Real vey1 = q1[IM2] * irho1;
      Real vez1 = q1[IM3] * irho1;
      Real Bnm1 = q1[IB1] * q1[IB1] + q1[IB2] * q1[IB2] + q1[IB3] * q1[IB3];
      Real vnm1 = vex1 * vex1 + vey1 * vey1 + vez1 * vez1;
      Real pre1 = (gm1) * (q1[IEN] - 0.5*(q1[IDN]*vnm1 + Bnm1));

      f1[IDN] = q1[IM1];
      f1[IM1] = q1[IM1] * vex1 + pre1 + 0.5 * Bnm1 - q1[IB1] * q1[IB1];
      f1[IM2] = q1[IM1] * vey1 - q1[IB1] * q1[IB2];
      f1[IM3] = q1[IM1] * vez1 - q1[IB1] * q1[IB3];
      f1[IEN] = vex1 * (q1[IEN] + pre1 + 0.5 * Bnm1) - q1[IB1] * (vex1 * q1[IB1] + vey1 * q1[IB2] + vez1 * q1[IB3]);
      f1[IB1] = 0.0;
      f1[IB2] = vex1 * q1[IB2] - vey1 * q1[IB1];
      f1[IB3] = vex1 * q1[IB3] - vez1 * q1[IB1];

      //--- f2 ---
      Real irho2 = 1.0 / q2[IDN];
      Real vex2 = q2[IM1] * irho2;
      Real vey2 = q2[IM2] * irho2;
      Real vez2 = q2[IM3] * irho2;
      Real Bnm2 = q2[IB1] * q2[IB1] + q2[IB2] * q2[IB2] + q2[IB3] * q2[IB3];
      Real vnm2 = vex2 * vex2 + vey2 * vey2 + vez2 * vez2;
      Real pre2 = (gm1) * (q2[IEN] - 0.5*(q2[IDN]*vnm2 + Bnm2));

      f2[IDN] = q2[IM1];
      f2[IM1] = q2[IM1] * vex2 + pre2 + 0.5 * Bnm2 - q2[IB1] * q2[IB1];
      f2[IM2] = q2[IM1] * vey2 - q2[IB1] * q2[IB2];
      f2[IM3] = q2[IM1] * vez2 - q2[IB1] * q2[IB3];
      f2[IEN] = vex2 * (q2[IEN] + pre2 + 0.5 * Bnm2) - q2[IB1] * (vex2 * q2[IB1] + vey2 * q2[IB2] + vez2 * q2[IB3]);
      f2[IB1] = 0.0;
      f2[IB2] = vex2 * q2[IB2] - vey2 * q2[IB1];
      f2[IB3] = vex2 * q2[IB3] - vez2 * q2[IB1];

      //--- f3 ---
      Real irho3 = 1.0 / q3[IDN];
      Real vex3 = q3[IM1] * irho3;
      Real vey3 = q3[IM2] * irho3;
      Real vez3 = q3[IM3] * irho3;
      Real Bnm3 = q3[IB1] * q3[IB1] + q3[IB2] * q3[IB2] + q3[IB3] * q3[IB3];
      Real vnm3 = vex3 * vex3 + vey3 * vey3 + vez3 * vez3;
      Real pre3 = (gm1) * (q3[IEN] - 0.5*(q3[IDN]*vnm3 + Bnm3));

      f3[IDN] = q3[IM1];
      f3[IM1] = q3[IM1] * vex3 + pre3 + 0.5 * Bnm3 - q3[IB1] * q3[IB1];
      f3[IM2] = q3[IM1] * vey3 - q3[IB1] * q3[IB2];
      f3[IM3] = q3[IM1] * vez3 - q3[IB1] * q3[IB3];
      f3[IEN] = vex3 * (q3[IEN] + pre3 + 0.5 * Bnm3) - q3[IB1] * (vex3 * q3[IB1] + vey3 * q3[IB2] + vez3 * q3[IB3]);
      f3[IB1] = 0.0;
      f3[IB2] = vex3 * q3[IB2] - vey3 * q3[IB1];
      f3[IB3] = vex3 * q3[IB3] - vez3 * q3[IB1];

      //--- Step 2. Scalar component-wise Lax-Friedrichs flux splitting
      //--- No characteristic decomposition is performed.

      // Compute the maximum wave speed over the stencil
      Real lambda_0 = eos.FastMagnetosonicSpeed( q0[IDN], pre0, q0[IB1], q0[IB2], q0[IB3]);
      Real lambda_1 = eos.FastMagnetosonicSpeed( q1[IDN], pre1, q1[IB1], q1[IB2], q1[IB3]);
      Real lambda_2 = eos.FastMagnetosonicSpeed( q2[IDN], pre2, q2[IB1], q2[IB2], q2[IB3]);
      Real lambda_3 = eos.FastMagnetosonicSpeed( q3[IDN], pre3, q3[IB1], q3[IB2], q3[IB3]);

      Real em = 1.0e-15;

      Real alpha = std::max({
          em,
          std::abs(vex0) + lambda_0,
          std::abs(vex1) + lambda_1,
          std::abs(vex2) + lambda_2,
          std::abs(vex3) + lambda_3,
      });

      // Split the physical flux at each stencil point
      for (int n = 0; n < NMHD; ++n) {
        fp0[n] = 0.5 * (f0[n] + alpha * q0[n]);
        fp1[n] = 0.5 * (f1[n] + alpha * q1[n]);
        fp2[n] = 0.5 * (f2[n] + alpha * q2[n]);
        // fp3[n] = 0.5 * (f3[n] + alpha * q3[n]); // not needed for WENO

        // fm0[n] = 0.5 * (f0[n] - alpha * q0[n]); // not needed for WENO
        fm1[n] = 0.5 * (f1[n] - alpha * q1[n]);
        fm2[n] = 0.5 * (f2[n] - alpha * q2[n]);
        fm3[n] = 0.5 * (f3[n] - alpha * q3[n]);
      }      

            //--- Step 3. Reconstruct each conserved flux component
      //--- at the interface between q1 and q2 (i-1/2).
      for (int n = 0; n < NMHD; ++n) {
        weno_sum[n] =
            WENO3(fp0[n], fp1[n], fp2[n])
          + WENO3(fm3[n], fm2[n], fm1[n]);
      }

      //--- Step 4. Store the numerical flux.
      cons.flux(ivx, IDN, k, j, i) = weno_sum[IDN];
      cons.flux(ivx, ivx, k, j, i) = weno_sum[IM1];
      cons.flux(ivx, ivy, k, j, i) = weno_sum[IM2];
      cons.flux(ivx, ivz, k, j, i) = weno_sum[IM3];
      cons.flux(ivx, IEN, k, j, i) = weno_sum[IEN];
      cons.flux(ivx, iBx, k, j, i) = weno_sum[IB1];
      cons.flux(ivx, iBy, k, j, i) = weno_sum[IB2];
      cons.flux(ivx, iBz, k, j, i) = weno_sum[IB3];
      

    });
  }
};

#endif // MHD_WENO3_HPP_            