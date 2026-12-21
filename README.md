# Spartha

`Spartha` is an arbitrarily high-order finite-difference code for solving the ideal magnetohydrodynamics (MHD) equations, built on the block-structured and performance-portable frameworks [Parthenon](https://github.com/lanl/parthenon) and [Kokkos](https://github.com/kokkos/kokkos). It combines Weighted Essentially Non-Oscillatory (WENO) schemes with Unstaggered Constrained Transport (UCT) to achieve high-order spatial accuracy while preserving the divergence-free constraint on the magnetic field. `Spartha` is developed alongside its sister code [AthenaPK](https://gitlab.com/theias/hpc/jmstone/athena-parthenon/athenapk), sharing the underlying Parthenon framework while providing an alternative approach to the numerical solution of the ideal MHD equations.


## Features/algorithms

- Ideal magnetohydrodynamics (MHD)
  - Arbitrarily high-order finite-difference WENO reconstruction (third-, fifth-, seventh-, and ninth-order)
  - Unstaggered Constrained Transport (UCT) for maintaining the divergence-free magnetic field constraint
  - All integrators currently supported by Parthenon: RK1, RK2, RK3, RK4, RK34 (SSP 4-stage RK3 Spiteri & Ruuth 2002), and VL2
  - Adiabatic equation of state
- Static and adaptive mesh refinement
- Problem generators for:
  - Shock-Tubes (Sod, Brio-Wu, Shu-Osher)
  - Circularly polarized Alfvén wave and linear waves
  - Cloud-Shock
  - Field-Loop
  - Orszag-Tang
  - Symmetric Implosion and 2D Riemann
  - Turbulence and Taylor-Green Vortex

## Getting in touch

If you
* encounter a bug or problem,
* have a feature request,
* would like to contribute, or
* have a general question or comment

please open an issue/merge request

## Getting started

### Installation

#### Dependencies

##### Required

* CMake 3.13 or greater
* C++20 compatible compiler
* Parthenon (using the submodule version provided by Spartha)
* Kokkos (using the submodule version provided by Spartha)

##### Optional

* MPI
* OpenMP (for host parallelism. Note that MPI is the recommended option for on-node parallelism.)
* HDF5 (for outputs)

#### Building Spartha

Obtain all (Spartha, Parthenon, and Kokkos) sources

    git clone https://github.com/wendelnc/spartha
    cd spartha

    # get submodules (mainly Kokkos and Parthenon)
    git submodule init
    git submodule update

Most of the general build instructions and options for Parthenon (see [here](https://github.com/lanl/parthenon/blob/develop/docs/building.md)) also apply to `Spartha`.
The following examples are a few standard cases.

Most simple configuration (only CPU, no MPI, no HDF5)

    # enabling Broadwell architecture (AVX2) instructions
    cmake -S. -Bbuild-host -DKokkos_ARCH_BDW=ON -DPARTHENON_DISABLE_MPI=ON -DPARTHENON_DISABLE_HDF5=ON ../
    cd build-host && make

An Intel Skylake system (AVX512 instructions) with NVidia Volta V100 GPUs and with MPI and HDF5 enabled (the latter is the default option, so they don't need to be specified)

    cmake -S. -Bbuild-gpu -DKokkos_ARCH_SKX=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_VOLTA70=ON ../
    cd build-gpu && make


#### Run Spartha

Some example input files are provided in the [inputs](inputs/) folder.

```bash
# for a simple shock tube test run
./bin/spartha -i ../inputs/sod.in
```

For examples of how to visualize simulation results, see the [`wendelnc/plotting_examples`](../../tree/wendelnc/plotting_examples) branch, which includes a Jupyter notebook demonstrating how to plot results from multiple input files.


