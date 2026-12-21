//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file hydro_weno9.hpp
//  \brief Lax-Friedrichs flux splitting for hydrodynamics
//
// Computes 1D Fluxes using a Finite Difference Lax-Friedrichs Flux Vector Splitting method
// Following Procedure 2.10 from the following paper:
// "Essentially Non-Oscillatory and Weighted Essentially Non-Oscillatory Schemes for Hyperbolic Conservation Laws"
// By: Chi-Wang Shu
// https://www3.nd.edu/~zxu2/acms60790S13/Shu-WENO-notes.pdf


#ifndef HYDRO_WENO9_HPP_
#define HYDRO_WENO9_HPP_

// C headers

// C++ headers
#include <algorithm> // max(), min()
#include <cmath>     // sqrt()
#include <iomanip>   // For std::setprecision
#include <fstream>   // For output

// Athena headers
#include "../../main.hpp"

#include "weno_recon.hpp"

using parthenon::ParArray4D;
using parthenon::Real;

//----------------------------------------------------------------------------------------
//! \fn void Hydro::LaxFriedrichsFlux
//  \brief The Lax-Friedrichs Flux Vector Splitting solver for hydrodynamics (adiabatic)

template <>
struct Reconstruct<Fluid::euler, Reconstruction::weno9> {
  static KOKKOS_INLINE_FUNCTION void
  Solve(parthenon::team_mbr_t const &member, const int k, const int j, const int il,
        const int iu, const int ivx, const parthenon::VariablePack<Real> &q,
        VariableFluxPack<Real> &cons, const AdiabaticHydroEOS &eos) {

    int ivy = IV1 + ((ivx - IV1) + 1) % 3;
    int ivz = IV1 + ((ivx - IV1) + 2) % 3;
    Real gamma;
    gamma = eos.GetGamma();
    Real gm1 = gamma - 1.0;
    Real igm1 = 1.0 / gm1;
    parthenon::par_for_inner(member, il, iu, [&](const int i) {
    
      Real q0[(NHYDRO)], q1[(NHYDRO)], q2[(NHYDRO)], q3[(NHYDRO)], q4[(NHYDRO)], q5[(NHYDRO)], q6[(NHYDRO)], q7[(NHYDRO)], q8[(NHYDRO)], q9[(NHYDRO)];
      Real f0[(NHYDRO)], f1[(NHYDRO)], f2[(NHYDRO)], f3[(NHYDRO)], f4[(NHYDRO)], f5[(NHYDRO)], f6[(NHYDRO)], f7[(NHYDRO)], f8[(NHYDRO)], f9[(NHYDRO)];
      Real fp0[(NHYDRO)], fp1[(NHYDRO)], fp2[(NHYDRO)], fp3[(NHYDRO)], fp4[(NHYDRO)], fp5[(NHYDRO)], fp6[(NHYDRO)], fp7[(NHYDRO)], fp8[(NHYDRO)], fp9[(NHYDRO)];
      Real fm0[(NHYDRO)], fm1[(NHYDRO)], fm2[(NHYDRO)], fm3[(NHYDRO)], fm4[(NHYDRO)], fm5[(NHYDRO)], fm6[(NHYDRO)], fm7[(NHYDRO)], fm8[(NHYDRO)], fm9[(NHYDRO)];
      Real weno_sum[NHYDRO];
   
      //--- Step 0.  Load states into local variables:
        
      if (ivx == IV1){
        q0[IDN] = cons(IDN, k, j, i - 5);
        q0[IM1] = cons(ivx, k, j, i - 5);
        q0[IM2] = cons(ivy, k, j, i - 5);
        q0[IM3] = cons(ivz, k, j, i - 5);
        q0[IEN] = cons(IEN, k, j, i - 5);

        q1[IDN] = cons(IDN, k, j, i - 4);
        q1[IM1] = cons(ivx, k, j, i - 4);
        q1[IM2] = cons(ivy, k, j, i - 4);
        q1[IM3] = cons(ivz, k, j, i - 4);
        q1[IEN] = cons(IEN, k, j, i - 4);

        q2[IDN] = cons(IDN, k, j, i - 3);
        q2[IM1] = cons(ivx, k, j, i - 3);
        q2[IM2] = cons(ivy, k, j, i - 3);
        q2[IM3] = cons(ivz, k, j, i - 3);
        q2[IEN] = cons(IEN, k, j, i - 3);

        q3[IDN] = cons(IDN, k, j, i - 2);
        q3[IM1] = cons(ivx, k, j, i - 2);
        q3[IM2] = cons(ivy, k, j, i - 2);
        q3[IM3] = cons(ivz, k, j, i - 2);
        q3[IEN] = cons(IEN, k, j, i - 2);

        q4[IDN] = cons(IDN, k, j, i - 1);
        q4[IM1] = cons(ivx, k, j, i - 1);
        q4[IM2] = cons(ivy, k, j, i - 1);
        q4[IM3] = cons(ivz, k, j, i - 1);
        q4[IEN] = cons(IEN, k, j, i - 1);

        q5[IDN] = cons(IDN, k, j, i);
        q5[IM1] = cons(ivx, k, j, i);
        q5[IM2] = cons(ivy, k, j, i);
        q5[IM3] = cons(ivz, k, j, i);
        q5[IEN] = cons(IEN, k, j, i);

        q6[IDN] = cons(IDN, k, j, i + 1);
        q6[IM1] = cons(ivx, k, j, i + 1);
        q6[IM2] = cons(ivy, k, j, i + 1);
        q6[IM3] = cons(ivz, k, j, i + 1);
        q6[IEN] = cons(IEN, k, j, i + 1);  

        q7[IDN] = cons(IDN, k, j, i + 2);
        q7[IM1] = cons(ivx, k, j, i + 2);
        q7[IM2] = cons(ivy, k, j, i + 2);
        q7[IM3] = cons(ivz, k, j, i + 2);
        q7[IEN] = cons(IEN, k, j, i + 2); 
        
        q8[IDN] = cons(IDN, k, j, i + 3);
        q8[IM1] = cons(ivx, k, j, i + 3);
        q8[IM2] = cons(ivy, k, j, i + 3);
        q8[IM3] = cons(ivz, k, j, i + 3);
        q8[IEN] = cons(IEN, k, j, i + 3); 
        
        q9[IDN] = cons(IDN, k, j, i + 4);
        q9[IM1] = cons(ivx, k, j, i + 4);
        q9[IM2] = cons(ivy, k, j, i + 4);
        q9[IM3] = cons(ivz, k, j, i + 4);
        q9[IEN] = cons(IEN, k, j, i + 4);              
      }
        
      if (ivx == IV2){
        q0[IDN] = cons(IDN, k, j - 5, i);
        q0[IM1] = cons(ivx, k, j - 5, i);
        q0[IM2] = cons(ivy, k, j - 5, i);
        q0[IM3] = cons(ivz, k, j - 5, i);
        q0[IEN] = cons(IEN, k, j - 5, i);

        q1[IDN] = cons(IDN, k, j - 4, i);
        q1[IM1] = cons(ivx, k, j - 4, i);
        q1[IM2] = cons(ivy, k, j - 4, i);
        q1[IM3] = cons(ivz, k, j - 4, i);
        q1[IEN] = cons(IEN, k, j - 4, i);

        q2[IDN] = cons(IDN, k, j - 3, i);
        q2[IM1] = cons(ivx, k, j - 3, i);
        q2[IM2] = cons(ivy, k, j - 3, i);
        q2[IM3] = cons(ivz, k, j - 3, i);
        q2[IEN] = cons(IEN, k, j - 3, i );
    
        q3[IDN] = cons(IDN, k, j - 2, i);
        q3[IM1] = cons(ivx, k, j - 2, i);
        q3[IM2] = cons(ivy, k, j - 2, i);
        q3[IM3] = cons(ivz, k, j - 2, i);
        q3[IEN] = cons(IEN, k, j - 2, i);

        q4[IDN] = cons(IDN, k, j - 1, i);
        q4[IM1] = cons(ivx, k, j - 1, i);
        q4[IM2] = cons(ivy, k, j - 1, i);
        q4[IM3] = cons(ivz, k, j - 1, i);
        q4[IEN] = cons(IEN, k, j - 1, i);

        q5[IDN] = cons(IDN, k, j, i);
        q5[IM1] = cons(ivx, k, j, i);
        q5[IM2] = cons(ivy, k, j, i);
        q5[IM3] = cons(ivz, k, j, i);
        q5[IEN] = cons(IEN, k, j, i);

        q6[IDN] = cons(IDN, k, j + 1, i);
        q6[IM1] = cons(ivx, k, j + 1, i);
        q6[IM2] = cons(ivy, k, j + 1, i);
        q6[IM3] = cons(ivz, k, j + 1, i);
        q6[IEN] = cons(IEN, k, j + 1, i);

        q7[IDN] = cons(IDN, k, j + 2, i);
        q7[IM1] = cons(ivx, k, j + 2, i);
        q7[IM2] = cons(ivy, k, j + 2, i);
        q7[IM3] = cons(ivz, k, j + 2, i);
        q7[IEN] = cons(IEN, k, j + 2, i);
        
        q8[IDN] = cons(IDN, k, j + 3, i);
        q8[IM1] = cons(ivx, k, j + 3, i);
        q8[IM2] = cons(ivy, k, j + 3, i);
        q8[IM3] = cons(ivz, k, j + 3, i);
        q8[IEN] = cons(IEN, k, j + 3, i);
        
        q9[IDN] = cons(IDN, k, j + 4, i);
        q9[IM1] = cons(ivx, k, j + 4, i);
        q9[IM2] = cons(ivy, k, j + 4, i);
        q9[IM3] = cons(ivz, k, j + 4, i);
        q9[IEN] = cons(IEN, k, j + 4, i);        
      }

      if (ivx == IV3){
        q0[IDN] = cons(IDN, k - 5, j, i);
        q0[IM1] = cons(ivx, k - 5, j, i);
        q0[IM2] = cons(ivy, k - 5, j, i);
        q0[IM3] = cons(ivz, k - 5, j, i);
        q0[IEN] = cons(IEN, k - 5, j, i);

        q1[IDN] = cons(IDN, k - 4, j, i);
        q1[IM1] = cons(ivx, k - 4, j, i);
        q1[IM2] = cons(ivy, k - 4, j, i);
        q1[IM3] = cons(ivz, k - 4, j, i);
        q1[IEN] = cons(IEN, k - 4, j, i);

        q2[IDN] = cons(IDN, k - 3, j, i);
        q2[IM1] = cons(ivx, k - 3, j, i);
        q2[IM2] = cons(ivy, k - 3, j, i);
        q2[IM3] = cons(ivz, k - 3, j, i);
        q2[IEN] = cons(IEN, k - 3, j, i );

        q3[IDN] = cons(IDN, k - 2, j, i);
        q3[IM1] = cons(ivx, k - 2, j, i);
        q3[IM2] = cons(ivy, k - 2, j, i);
        q3[IM3] = cons(ivz, k - 2, j, i);
        q3[IEN] = cons(IEN, k - 2, j, i);

        q4[IDN] = cons(IDN, k - 1, j, i);
        q4[IM1] = cons(ivx, k - 1, j, i);
        q4[IM2] = cons(ivy, k - 1, j, i);
        q4[IM3] = cons(ivz, k - 1, j, i);
        q4[IEN] = cons(IEN, k - 1, j, i);
   
        q5[IDN] = cons(IDN, k, j, i);
        q5[IM1] = cons(ivx, k, j, i);
        q5[IM2] = cons(ivy, k, j, i);
        q5[IM3] = cons(ivz, k, j, i);
        q5[IEN] = cons(IEN, k, j, i);

        q6[IDN] = cons(IDN, k + 1, j, i);
        q6[IM1] = cons(ivx, k + 1, j, i);
        q6[IM2] = cons(ivy, k + 1, j, i);
        q6[IM3] = cons(ivz, k + 1, j, i);
        q6[IEN] = cons(IEN, k + 1, j, i);

        q7[IDN] = cons(IDN, k + 2, j, i);
        q7[IM1] = cons(ivx, k + 2, j, i);
        q7[IM2] = cons(ivy, k + 2, j, i);
        q7[IM3] = cons(ivz, k + 2, j, i);
        q7[IEN] = cons(IEN, k + 2, j, i);

        q8[IDN] = cons(IDN, k + 3, j, i);
        q8[IM1] = cons(ivx, k + 3, j, i);
        q8[IM2] = cons(ivy, k + 3, j, i);
        q8[IM3] = cons(ivz, k + 3, j, i);
        q8[IEN] = cons(IEN, k + 3, j, i);

        q9[IDN] = cons(IDN, k + 4, j, i);
        q9[IM1] = cons(ivx, k + 4, j, i);
        q9[IM2] = cons(ivy, k + 4, j, i);
        q9[IM3] = cons(ivz, k + 4, j, i);
        q9[IEN] = cons(IEN, k + 4, j, i);
      }

      //--- Step 1.  Compute the physical flux at each grid point:

      //--- f0 ---
      Real irho0 = 1.0 / q0[IDN];
      Real vex0 = q0[IM1] * irho0;
      Real vey0 = q0[IM2] * irho0;
      Real vez0 = q0[IM3] * irho0;
      Real vnm0 = vex0 * vex0 + vey0 * vey0 + vez0 * vez0;
      Real pre0 = (gm1) * (q0[IEN] - 0.5*q0[IDN]*vnm0);

      f0[IDN] = q0[IM1];
      f0[IM1] = q0[IM1] * vex0 + pre0;
      f0[IM2] = q0[IM1] * vey0;
      f0[IM3] = q0[IM1] * vez0;
      f0[IEN] = vex0 * (q0[IEN] + pre0);

      //--- f1 ---
      Real irho1 = 1.0 / q1[IDN];
      Real vex1 = q1[IM1] * irho1;
      Real vey1 = q1[IM2] * irho1;
      Real vez1 = q1[IM3] * irho1;
      Real vnm1 = vex1 * vex1 + vey1 * vey1 + vez1 * vez1;
      Real pre1 = (gm1) * (q1[IEN] - 0.5*q1[IDN]*vnm1);

      f1[IDN] = q1[IM1];
      f1[IM1] = q1[IM1] * vex1 + pre1;
      f1[IM2] = q1[IM1] * vey1;
      f1[IM3] = q1[IM1] * vez1;
      f1[IEN] = vex1 * (q1[IEN] + pre1);

      //--- f2 ---
      Real irho2 = 1.0 / q2[IDN];
      Real vex2 = q2[IM1] * irho2;
      Real vey2 = q2[IM2] * irho2;
      Real vez2 = q2[IM3] * irho2;
      Real vnm2 = vex2 * vex2 + vey2 * vey2 + vez2 * vez2;
      Real pre2 = (gm1) * (q2[IEN] - 0.5*q2[IDN]*vnm2);

      f2[IDN] = q2[IM1];
      f2[IM1] = q2[IM1] * vex2 + pre2;
      f2[IM2] = q2[IM1] * vey2;
      f2[IM3] = q2[IM1] * vez2;
      f2[IEN] = vex2 * (q2[IEN] + pre2);

      //--- f3 ---
      Real irho3 = 1.0 / q3[IDN];
      Real vex3 = q3[IM1] * irho3;
      Real vey3 = q3[IM2] * irho3;
      Real vez3 = q3[IM3] * irho3;
      Real vnm3 = vex3 * vex3 + vey3 * vey3 + vez3 * vez3;
      Real pre3 = (gm1) * (q3[IEN] - 0.5*q3[IDN]*vnm3);

      f3[IDN] = q3[IM1];
      f3[IM1] = q3[IM1] * vex3 + pre3;
      f3[IM2] = q3[IM1] * vey3;
      f3[IM3] = q3[IM1] * vez3;
      f3[IEN] = vex3 * (q3[IEN] + pre3);

      //--- f4 ---
      Real irho4 = 1.0 / q4[IDN];
      Real vex4 = q4[IM1] * irho4;
      Real vey4 = q4[IM2] * irho4;
      Real vez4 = q4[IM3] * irho4;
      Real vnm4 = vex4 * vex4 + vey4 * vey4 + vez4 * vez4;
      Real pre4 = (gm1) * (q4[IEN] - 0.5*q4[IDN]*vnm4);

      f4[IDN] = q4[IM1];
      f4[IM1] = q4[IM1] * vex4 + pre4;
      f4[IM2] = q4[IM1] * vey4;
      f4[IM3] = q4[IM1] * vez4;
      f4[IEN] = vex4 * (q4[IEN] + pre4);

      //--- f5 ---
      Real irho5 = 1.0 / q5[IDN];
      Real vex5 = q5[IM1] * irho5;
      Real vey5 = q5[IM2] * irho5;
      Real vez5 = q5[IM3] * irho5;
      Real vnm5 = vex5 * vex5 + vey5 * vey5 + vez5 * vez5;
      Real pre5 = (gm1) * (q5[IEN] - 0.5*q5[IDN]*vnm5);

      f5[IDN] = q5[IM1];
      f5[IM1] = q5[IM1] * vex5 + pre5;
      f5[IM2] = q5[IM1] * vey5;
      f5[IM3] = q5[IM1] * vez5;
      f5[IEN] = vex5 * (q5[IEN] + pre5);

      //--- f6 ---
      Real irho6 = 1.0 / q6[IDN];
      Real vex6 = q6[IM1] * irho6;
      Real vey6 = q6[IM2] * irho6;
      Real vez6 = q6[IM3] * irho6;
      Real vnm6 = vex6 * vex6 + vey6 * vey6 + vez6 * vez6;
      Real pre6 = (gm1) * (q6[IEN] - 0.5*q6[IDN]*vnm6);

      f6[IDN] = q6[IM1];
      f6[IM1] = q6[IM1] * vex6 + pre6;
      f6[IM2] = q6[IM1] * vey6;
      f6[IM3] = q6[IM1] * vez6;
      f6[IEN] = vex6 * (q6[IEN] + pre6);

      //--- f7 ---
      Real irho7 = 1.0 / q7[IDN];
      Real vex7 = q7[IM1] * irho7;
      Real vey7 = q7[IM2] * irho7;
      Real vez7 = q7[IM3] * irho7;
      Real vnm7 = vex7 * vex7 + vey7 * vey7 + vez7 * vez7;
      Real pre7 = (gm1) * (q7[IEN] - 0.5*q7[IDN]*vnm7);

      f7[IDN] = q7[IM1];
      f7[IM1] = q7[IM1] * vex7 + pre7;
      f7[IM2] = q7[IM1] * vey7;
      f7[IM3] = q7[IM1] * vez7;
      f7[IEN] = vex7 * (q7[IEN] + pre7);

      //--- f8 ---
      Real irho8 = 1.0 / q8[IDN];
      Real vex8 = q8[IM1] * irho8;
      Real vey8 = q8[IM2] * irho8;
      Real vez8 = q8[IM3] * irho8;
      Real vnm8 = vex8 * vex8 + vey8 * vey8 + vez8 * vez8;
      Real pre8 = (gm1) * (q8[IEN] - 0.5*q8[IDN]*vnm8);

      f8[IDN] = q8[IM1];
      f8[IM1] = q8[IM1] * vex8 + pre8;
      f8[IM2] = q8[IM1] * vey8;
      f8[IM3] = q8[IM1] * vez8;
      f8[IEN] = vex8 * (q8[IEN] + pre8);

      //--- f9 ---
      Real irho9 = 1.0 / q9[IDN];
      Real vex9 = q9[IM1] * irho9;
      Real vey9 = q9[IM2] * irho9;
      Real vez9 = q9[IM3] * irho9;
      Real vnm9 = vex9 * vex9 + vey9 * vey9 + vez9 * vez9;
      Real pre9 = (gm1) * (q9[IEN] - 0.5*q9[IDN]*vnm9);

      f9[IDN] = q9[IM1];
      f9[IM1] = q9[IM1] * vex9 + pre9;
      f9[IM2] = q9[IM1] * vey9;
      f9[IM3] = q9[IM1] * vez9;
      f9[IEN] = vex9 * (q9[IEN] + pre9);

      //--- Step 2. Scalar component-wise Lax-Friedrichs flux splitting
      //--- No characteristic decomposition is performed.

      // Compute the maximum Euler wave speed over the stencil.
      Real a0 = std::sqrt(gamma * pre0 / q0[IDN]);
      Real a1 = std::sqrt(gamma * pre1 / q1[IDN]);
      Real a2 = std::sqrt(gamma * pre2 / q2[IDN]);
      Real a3 = std::sqrt(gamma * pre3 / q3[IDN]);
      Real a4 = std::sqrt(gamma * pre4 / q4[IDN]);
      Real a5 = std::sqrt(gamma * pre5 / q5[IDN]);
      Real a6 = std::sqrt(gamma * pre6 / q6[IDN]);
      Real a7 = std::sqrt(gamma * pre7 / q7[IDN]);
      Real a8 = std::sqrt(gamma * pre8 / q8[IDN]);
      Real a9 = std::sqrt(gamma * pre9 / q9[IDN]);
      
      Real em = 1.0e-15;

      Real alpha = std::max({
          em,
          std::abs(vex0) + a0,
          std::abs(vex1) + a1,
          std::abs(vex2) + a2,
          std::abs(vex3) + a3,
          std::abs(vex4) + a4,
          std::abs(vex5) + a5,
          std::abs(vex6) + a6,
          std::abs(vex7) + a7,
          std::abs(vex8) + a8,
          std::abs(vex9) + a9          
      });

      // Split the physical flux at each stencil point.

      for (int n = 0; n < NHYDRO; ++n) {
        fp0[n] = 0.5 * (f0[n] + alpha * q0[n]);
        fp1[n] = 0.5 * (f1[n] + alpha * q1[n]);
        fp2[n] = 0.5 * (f2[n] + alpha * q2[n]);
        fp3[n] = 0.5 * (f3[n] + alpha * q3[n]);
        fp4[n] = 0.5 * (f4[n] + alpha * q4[n]);
        fp5[n] = 0.5 * (f5[n] + alpha * q5[n]);
        fp6[n] = 0.5 * (f6[n] + alpha * q6[n]);
        fp7[n] = 0.5 * (f7[n] + alpha * q7[n]);
        fp8[n] = 0.5 * (f8[n] + alpha * q8[n]);
        // fp9[n] = 0.5 * (f9[n] + alpha * q9[n]);

        // fm0[n] = 0.5 * (f0[n] - alpha * q0[n]);
        fm1[n] = 0.5 * (f1[n] - alpha * q1[n]);
        fm2[n] = 0.5 * (f2[n] - alpha * q2[n]);
        fm3[n] = 0.5 * (f3[n] - alpha * q3[n]);
        fm4[n] = 0.5 * (f4[n] - alpha * q4[n]);
        fm5[n] = 0.5 * (f5[n] - alpha * q5[n]);
        fm6[n] = 0.5 * (f6[n] - alpha * q6[n]);
        fm7[n] = 0.5 * (f7[n] - alpha * q7[n]);
        fm8[n] = 0.5 * (f8[n] - alpha * q8[n]);
        fm9[n] = 0.5 * (f9[n] - alpha * q9[n]);
      }

      //--- Step 3. Reconstruct each conserved flux component
      //--- at the interface between q1 and q2 (i-1/2).

      for (int jjj = 0; jjj < NHYDRO; ++jjj) {     
        weno_sum[jjj] = WENO9(fp0[jjj], fp1[jjj], fp2[jjj], fp3[jjj], fp4[jjj], fp5[jjj], fp6[jjj], fp7[jjj], fp8[jjj]) 
                      + WENO9(fm9[jjj], fm8[jjj], fm7[jjj], fm6[jjj], fm5[jjj], fm4[jjj], fm3[jjj], fm2[jjj], fm1[jjj]);  
      }

      //--- Step 4. Store the numerical flux.

      cons.flux(ivx, IDN, k, j, i) = weno_sum[IDN];
      cons.flux(ivx, ivx, k, j, i) = weno_sum[IM1];
      cons.flux(ivx, ivy, k, j, i) = weno_sum[IM2];
      cons.flux(ivx, ivz, k, j, i) = weno_sum[IM3];
      cons.flux(ivx, IEN, k, j, i) = weno_sum[IEN];
      
    });
  }
};

#endif // HYDRO_WENO9_HPP_            