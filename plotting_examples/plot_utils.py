import yt
yt.set_log_level(50)

import numpy as np

import matplotlib
import matplotlib.pyplot as plt

# ============================================================
# Matplotlib settings
# ============================================================

# https://www-sciencedirect-com.proxy2.cl.msu.edu/journal/journal-of-computational-physics/publish/guide-for-authors#writing-and-formatting-figures-images-and-other-artwork
# Minimum resolution 300 dpi (min. width: single column: 1063 pixels; full page: 2244 pixels)
width_col = 3.55 # 3.55 x 300 dpi = 1,065 pixels
width_full = 7.48 # 7.48 x 300 dpi = 2,244 pixels

SMALL_SIZE = 12
MEDIUM_SIZE = 14
BIGGER_SIZE = 16

matplotlib.rc('font', size=SMALL_SIZE)          # controls default text sizes
matplotlib.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
matplotlib.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
matplotlib.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
matplotlib.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
matplotlib.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
matplotlib.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title


# ============================================================
# Common colors
# ============================================================

tol_col = {
    1:  "#D6D9FF",
    2:  "#BF59D1",
    3:  "#6A1AB2",
    4:  "#1F78C1",
    5:  "#009E8F",
    6:  "#3AA655",
    7:  "#F1C40F",
    8:  "#E67E22",
    9:  "#C0392B",
    10: "#6E2C00",
}

# ============================================================
# Common line styles
# ============================================================

line_styles = [(0, ()), 
               (0, (5, 1)),
               (0, (3, 1, 1, 1)),
               (0, (3, 2, 1, 2)),
               (0, (1, 1)),
               (0, (1, 2))]

# ============================================================
# 1D loader
# ============================================================

def load_blocked_1D(phdf_path, nx=1024, gamma=2.0, mhd=False):

    ds = yt.load(phdf_path)

    # --------------------------------------------------------
    # Allocate global 1D arrays
    # --------------------------------------------------------

    grid = np.zeros(nx)

    rho = np.zeros(nx)
    vex = np.zeros(nx)
    vey = np.zeros(nx)
    vez = np.zeros(nx)
    pre = np.zeros(nx)

    if mhd:
        Bx = np.zeros(nx)
        By = np.zeros(nx)
        Bz = np.zeros(nx)

    t = float(ds.current_time)

    # --------------------------------------------------------
    # Loop over mesh blocks
    # --------------------------------------------------------

    for g in ds.index.grids:

        grid_block = g[('parthenon', 'x')].v

        rho_block = g[("parthenon", "prim_density")].v
        vex_block = g[("parthenon", "prim_velocity_1")].v
        vey_block = g[("parthenon", "prim_velocity_2")].v
        vez_block = g[("parthenon", "prim_velocity_3")].v
        pre_block = g[("parthenon", "prim_pressure")].v

        if mhd:
            Bx_block = g[("parthenon", "prim_magnetic_field_1")].v
            By_block = g[("parthenon", "prim_magnetic_field_2")].v
            Bz_block = g[("parthenon", "prim_magnetic_field_3")].v

        # Global starting index
        i0, j0, k0 = g.get_global_startindex()

        # Number of cells in each direction
        ni, nj, nk = rho_block.shape

        # 1D x1 problem

        grid[i0:i0 + ni] = grid_block[:, 0, 0]

        rho[i0:i0 + ni] = rho_block[:, 0, 0]
        vex[i0:i0 + ni] = vex_block[:, 0, 0]
        vey[i0:i0 + ni] = vey_block[:, 0, 0]
        vez[i0:i0 + ni] = vez_block[:, 0, 0]
        pre[i0:i0 + ni] = pre_block[:, 0, 0]

        if mhd:
            Bx[i0:i0 + ni] = Bx_block[:, 0, 0]
            By[i0:i0 + ni] = By_block[:, 0, 0]
            Bz[i0:i0 + ni] = Bz_block[:, 0, 0]

    # --------------------------------------------------------
    # Total energy density
    # --------------------------------------------------------

    E = pre / (gamma - 1.0) + (0.5 * rho * (vex**2 + vey**2 + vez**2))

    if mhd:
        E += 0.5 * (Bx**2 + By**2 + Bz**2)

    # --------------------------------------------------------
    # Build return dictionary
    # --------------------------------------------------------

    data = {
        "grid": grid,
        "rho": rho,
        "vex": vex,
        "vey": vey,
        "vez": vez,
        "pre": pre,
        "E": E,
        "t": t,
    }

    if mhd:
        data.update({
            "Bx": Bx,
            "By": By,
            "Bz": Bz,
        })

    return data

# ============================================================
# 2D loader
# ============================================================

def load_blocked_2D(phdf_path, nx=512, ny=512, gamma=2.0, mhd=False):

    ds = yt.load(phdf_path)

    # --------------------------------------------------------
    # Allocate global 1D arrays
    # --------------------------------------------------------

    grid = np.zeros((nx, ny))

    rho = np.zeros((nx, ny))
    vex = np.zeros((nx, ny))
    vey = np.zeros((nx, ny))
    vez = np.zeros((nx, ny))
    pre = np.zeros((nx, ny))

    if mhd:
        Bx = np.zeros((nx, ny))
        By = np.zeros((nx, ny))
        Bz = np.zeros((nx, ny))

        Ax = np.zeros((nx, ny))
        Ay = np.zeros((nx, ny))
        Az = np.zeros((nx, ny))

    t = float(ds.current_time)

    # --------------------------------------------------------
    # Loop over mesh blocks
    # --------------------------------------------------------

    for g in ds.index.grids:

        grid_block = g[('parthenon', 'x')].v

        rho_block = g[("parthenon", "prim_density")].v
        vex_block = g[("parthenon", "prim_velocity_1")].v
        vey_block = g[("parthenon", "prim_velocity_2")].v
        vez_block = g[("parthenon", "prim_velocity_3")].v
        pre_block = g[("parthenon", "prim_pressure")].v

        if mhd:
            Bx_block = g[("parthenon", "prim_magnetic_field_1")].v
            By_block = g[("parthenon", "prim_magnetic_field_2")].v
            Bz_block = g[("parthenon", "prim_magnetic_field_3")].v            
            
            Ax_block = g[("parthenon", "prim_magnetic_potential_1")].v
            Ay_block = g[("parthenon", "prim_magnetic_potential_2")].v
            Az_block = g[("parthenon", "prim_magnetic_potential_3")].v

        # Global starting index
        i0, j0, k0 = g.get_global_startindex()

        # Number of cells in each direction
        ni, nj, nk = rho_block.shape

        # 1D x1 problem
        grid[i0:i0 + ni, j0:j0 + nj] = grid_block[:, :, 0]

        rho[i0:i0 + ni, j0:j0 + nj] = rho_block[:, :, 0]
        vex[i0:i0 + ni, j0:j0 + nj] = vex_block[:, :, 0]
        vey[i0:i0 + ni, j0:j0 + nj] = vey_block[:, :, 0]
        vez[i0:i0 + ni, j0:j0 + nj] = vez_block[:, :, 0]
        pre[i0:i0 + ni, j0:j0 + nj] = pre_block[:, :, 0]

        if mhd:
            Bx[i0:i0 + ni, j0:j0 + nj] = Bx_block[:, :, 0]
            By[i0:i0 + ni, j0:j0 + nj] = By_block[:, :, 0]
            Bz[i0:i0 + ni, j0:j0 + nj] = Bz_block[:, :, 0]

            Ax[i0:i0 + ni, j0:j0 + nj] = Ax_block[:, :, 0]
            Ay[i0:i0 + ni, j0:j0 + nj] = Ay_block[:, :, 0]
            Az[i0:i0 + ni, j0:j0 + nj] = Az_block[:, :, 0]

    # --------------------------------------------------------
    # Total energy density
    # --------------------------------------------------------

    E = pre / (gamma - 1.0) + (0.5 * rho * (vex**2 + vey**2 + vez**2))

    if mhd:
        E += 0.5 * (Bx**2 + By**2 + Bz**2)

    # --------------------------------------------------------
    # Build return dictionary
    # --------------------------------------------------------

    data = {
        "grid": grid,
        "rho": rho,
        "vex": vex,
        "vey": vey,
        "vez": vez,
        "pre": pre,
        "E": E,
        "t": t,
    }

    if mhd:
        data.update({
            "Bx": Bx,
            "By": By,
            "Bz": Bz,
            "Ax": Ax,
            "Ay": Ay,
            "Az": Az,
        })

    return data

# ============================================================
# 3D loader
# ============================================================

def load_blocked_3D(phdf_path, nx=64, ny=64, nz=64, gamma=2.0, mhd=False):

    ds = yt.load(phdf_path)

    # --------------------------------------------------------
    # Allocate global 1D arrays
    # --------------------------------------------------------

    grid = np.zeros((nx, ny, nz))

    rho = np.zeros((nx, ny, nz))
    vex = np.zeros((nx, ny, nz))
    vey = np.zeros((nx, ny, nz))
    vez = np.zeros((nx, ny, nz))
    pre = np.zeros((nx, ny, nz))

    if mhd:
        Bx = np.zeros((nx, ny, nz))
        By = np.zeros((nx, ny, nz))
        Bz = np.zeros((nx, ny, nz))

        Ax = np.zeros((nx, ny, nz))
        Ay = np.zeros((nx, ny, nz))
        Az = np.zeros((nx, ny, nz))

    t = float(ds.current_time)

    # --------------------------------------------------------
    # Loop over mesh blocks
    # --------------------------------------------------------

    for g in ds.index.grids:

        grid_block = g[('parthenon', 'x')].v

        rho_block = g[("parthenon", "prim_density")].v
        vex_block = g[("parthenon", "prim_velocity_1")].v
        vey_block = g[("parthenon", "prim_velocity_2")].v
        vez_block = g[("parthenon", "prim_velocity_3")].v
        pre_block = g[("parthenon", "prim_pressure")].v

        if mhd:
            Bx_block = g[("parthenon", "prim_magnetic_field_1")].v
            By_block = g[("parthenon", "prim_magnetic_field_2")].v
            Bz_block = g[("parthenon", "prim_magnetic_field_3")].v

            Ax_block = g[("parthenon", "prim_magnetic_potential_1")].v
            Ay_block = g[("parthenon", "prim_magnetic_potential_2")].v
            Az_block = g[("parthenon", "prim_magnetic_potential_3")].v

        # Global starting index
        i0, j0, k0 = g.get_global_startindex()

        # Number of cells in each direction
        ni, nj, nk = rho_block.shape

        # 1D x1 problem
        grid[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = grid_block[:, :, :]
       
        rho[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = rho_block[:, :, :]
        vex[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = vex_block[:, :, :]
        vey[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = vey_block[:, :, :]
        vez[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = vez_block[:, :, :]
        pre[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = pre_block[:, :, :]

        if mhd:
            Bx[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = Bx_block[:, :, :]
            By[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = By_block[:, :, :]
            Bz[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = Bz_block[:, :, :]

            Ax[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = Ax_block[:, :, :]
            Ay[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = Ay_block[:, :, :]
            Az[i0:i0 + ni, j0:j0 + nj, k0:k0 + nk] = Az_block[:, :, :]

    # --------------------------------------------------------
    # Total energy density
    # --------------------------------------------------------

    E = pre / (gamma - 1.0) + (0.5 * rho * (vex**2 + vey**2 + vez**2))

    if mhd:
        E += 0.5 * (Bx**2 + By**2 + Bz**2)

    # --------------------------------------------------------
    # Build return dictionary
    # --------------------------------------------------------

    data = {
        "grid": grid,
        "rho": rho,
        "vex": vex,
        "vey": vey,
        "vez": vez,
        "pre": pre,
        "E": E,
        "t": t,
    }

    if mhd:
        data.update({
            "Bx": Bx,
            "By": By,
            "Bz": Bz,
            "Ax": Ax,
            "Ay": Ay,
            "Az": Az,
        })

    return data

# ============================================================
# Plot 1D Euler 
# ============================================================

def plot_euler_1D(vars, title):
    
    title_fs = 12; label_fs = 10; legend_fs = 10; suptitle_fs = 14

    line_width = 1.5; major_grid_width = 0.8; minor_grid_width = 0.5

    line_color = tol_col[3]
    line_style = line_styles[0]

    fig, plots = plt.subplots(2, 2, figsize=(2.2*width_full, 2.0*width_col), dpi=300)

    t = vars['t']

    fig.suptitle(f'{title} at t = %.2f' % t, fontsize=suptitle_fs)

    plot_data = [
        (vars['grid'], vars['rho'], 'Density'),
        (vars['grid'], vars['pre'], 'Pressure'),
        (vars['grid'], vars['E'], 'Total Energy'),
        (vars['grid'], vars['vex'], 'X Velocity'),
        # (vars['grid'], vars['vey'], 'Y Velocity'),
        # (vars['grid'], vars['vez'], 'Z Velocity'),
    ]

    for ax, (x, y, title) in zip(plots.flat, plot_data):
        ax.plot(
            x, y,
            color=line_color,
            linestyle=line_style,
            linewidth=line_width,
        )

        ax.set_xlim([vars['grid'].min(), vars['grid'].max()])
        ax.set_title(title, fontsize=title_fs)

        ax.grid(which='major', color='whitesmoke', linestyle='-', linewidth=major_grid_width)
        ax.minorticks_on()
        ax.grid(which='minor', color='whitesmoke', linestyle=':', linewidth=minor_grid_width)

    # Shared figure legend
    handles, labels = plots[0][0].get_legend_handles_labels()
    # fig.legend(handles, labels, loc='upper right', fontsize=legend_fs)

    plt.show()

# ============================================================
# Plot 1D MHD 
# ============================================================

def plot_mhd_1D(vars, title):
    
    title_fs = 12; label_fs = 10; legend_fs = 10; suptitle_fs = 14

    line_width = 1.5; major_grid_width = 0.8; minor_grid_width = 0.5

    line_color = tol_col[3]
    line_style = line_styles[0]

    fig, plots = plt.subplots(2, 3, figsize=(1.8*width_full, 2.0*width_col), dpi=300)

    t = vars['t']

    fig.suptitle(f'{title} at t = %.2f' % t, fontsize=suptitle_fs)

    plot_data = [
        (vars['grid'], vars['rho'], 'Density'),
        (vars['grid'], vars['pre'], 'Pressure'),
        (vars['grid'], vars['E'], 'Total Energy'),
        (vars['grid'], vars['vex'], 'X Velocity'),
        (vars['grid'], vars['vey'], 'Y Velocity'),
        # (vars['grid'], vars['vez'], 'Z Velocity'),
        # (vars['grid'], vars['Bx'], 'X Magnetic Field'),
        (vars['grid'], vars['By'], 'Y Magnetic Field'),
        # (vars['grid'], vars['Bz'], 'Z Magnetic Field'),
    ]

    for ax, (x, y, title) in zip(plots.flat, plot_data):
        ax.plot(
            x, y,
            color=line_color,
            linestyle=line_style,
            linewidth=line_width,
        )

        ax.set_xlim([vars['grid'].min(), vars['grid'].max()])
        ax.set_title(title, fontsize=title_fs)

        ax.grid(which='major', color='whitesmoke', linestyle='-', linewidth=major_grid_width)
        ax.minorticks_on()
        ax.grid(which='minor', color='whitesmoke', linestyle=':', linewidth=minor_grid_width)

    # Shared figure legend
    handles, labels = plots[0][0].get_legend_handles_labels()
    # fig.legend(handles, labels, loc='upper right', fontsize=legend_fs)

    plt.show()

# ============================================================
# Plot 2D Euler 
# ============================================================

def plot_euler_2D(vars, title):

    title_fs = 12; label_fs = 10; suptitle_fs = 14

    # Create figure
    fig, plots = plt.subplots(2, 3, figsize=(1.2*width_full, 1.5*width_col), dpi=300)

    t = vars['t']

    fig.suptitle(f'{title} at t = %.2f' % t, fontsize=suptitle_fs)

    # Extract 2D data
    plot_data = [
        (np.squeeze(vars['rho']), 'Density'),
        (np.squeeze(vars['pre']), 'Pressure'),
        (np.squeeze(vars['E']), 'Total Energy'),
        (np.squeeze(vars['vex']), 'X Velocity'),
        (np.squeeze(vars['vey']), 'Y Velocity'),
        (np.squeeze(vars['vez']), 'Z Velocity'),
    ]

    # Spatial extent
    extent = [vars['grid'].min(), vars['grid'].max(), vars['grid'].min(), vars['grid'].max()]

    # Plot each variable
    for ax, (data, title) in zip(plots.flat, plot_data):

        im = ax.imshow(
            data,
            origin='lower',
            extent=extent,
            aspect='equal',
            interpolation='nearest',
            cmap='viridis'
        )

        ax.set_title(title, fontsize=title_fs)

        ax.tick_params(labelsize=label_fs)

        # Individual colorbar
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


    plt.tight_layout(rect=[0, 0, 1, 0.98])

    plt.show()

# ============================================================
# Plot 2D MHD 
# ============================================================

def plot_mhd_2D(vars, title):

    title_fs = 12; label_fs = 10; suptitle_fs = 14

    # Create figure
    fig, plots = plt.subplots(4, 3, figsize=(1.6*width_full, 1.8*width_full), dpi=300)

    t = vars['t']

    fig.suptitle(f'{title} at t = %.2f' % t, fontsize=suptitle_fs)

    # Extract 2D data
    plot_data = [
        (np.squeeze(vars['rho']), 'Density'),
        (np.squeeze(vars['pre']), 'Pressure'),
        (np.squeeze(vars['E']), 'Total Energy'),
        (np.squeeze(vars['vex']), 'X Velocity'),
        (np.squeeze(vars['vey']), 'Y Velocity'),
        (np.squeeze(vars['vez']), 'Z Velocity'),
        (np.squeeze(vars['Bx']), 'X Magnetic Field'),
        (np.squeeze(vars['By']), 'Y Magnetic Field'),
        (np.squeeze(vars['Bz']), 'Z Magnetic Field'),
        (np.squeeze(vars['Ax']), 'X Magnetic Vector Potential'),
        (np.squeeze(vars['Ay']), 'Y Magnetic Vector Potential'),
        (np.squeeze(vars['Az']), 'Z Magnetic Vector Potential'),
    ]

    # Spatial extent
    extent = [vars['grid'].min(), vars['grid'].max(), vars['grid'].min(), vars['grid'].max()]

    # Plot each variable
    for ax, (data, title) in zip(plots.flat, plot_data):

        im = ax.imshow(
            data.T,
            origin='lower',
            extent=extent,
            aspect='equal',
            interpolation='nearest',
            cmap='viridis'
        )

        ax.set_title(title, fontsize=title_fs)

        ax.tick_params(labelsize=label_fs)

        # Individual colorbar
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


    plt.tight_layout(rect=[0, 0, 1, 0.98])

    plt.show()

# ============================================================
# Plot 3D MHD 
# ============================================================

def plot_mhd_3D(vars, title, slice_axis=0, slice_idx=None):

    title_fs = 12; label_fs = 10; suptitle_fs = 14

    # Create figure
    fig, plots = plt.subplots(4, 3, figsize=(1.6*width_full, 1.8*width_full), dpi=300)

    t = vars['t']

    fig.suptitle(f'{title} at t = %.2f' % t, fontsize=suptitle_fs)

    # Extract 3D data
    plot_data = [
        (vars['rho'], 'Density'),
        (vars['pre'], 'Pressure'),
        (vars['E'], 'Total Energy'),
        (vars['vex'], 'X Velocity'),
        (vars['vey'], 'Y Velocity'),
        (vars['vez'], 'Z Velocity'),
        (vars['Bx'], 'X Magnetic Field'),
        (vars['By'], 'Y Magnetic Field'),
        (vars['Bz'], 'Z Magnetic Field'),
        (vars['Ax'], 'X Magnetic Vector Potential'),
        (vars['Ay'], 'Y Magnetic Vector Potential'),
        (vars['Az'], 'Z Magnetic Vector Potential'),
    ]

    if slice_idx is None:
        slice_idx = vars['rho'].shape[slice_axis] // 2


    # Spatial extent
    extent = [vars['grid'].min(), vars['grid'].max(), vars['grid'].min(), vars['grid'].max()]

    # Plot each variable
    for ax, (data, title) in zip(plots.flat, plot_data):

        # Extract 2D slice
        if slice_axis == 0:
            slice_data = data[slice_idx, :, :]
        elif slice_axis == 1:
            slice_data = data[:, slice_idx, :]
        elif slice_axis == 2:
            slice_data = data[:, :, slice_idx]
        else:
            raise ValueError("slice_axis must be 0, 1, or 2")
        
        im = ax.imshow(
            slice_data.T,
            origin='lower',
            extent=extent,
            aspect='equal',
            interpolation='nearest',
            cmap='viridis'
        )

        ax.set_title(title, fontsize=title_fs)

        ax.tick_params(labelsize=label_fs)

        # Individual colorbar
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


    plt.tight_layout(rect=[0, 0, 1, 0.98])

    plt.show()

# ============================================================
# Plot 3D MHD Energy Spectra
# ============================================================

def plot_energy_spectra_3D(vars, title, remove_mean=True, show_reference=False):

    # --------------------------------------------------------
    # Extract data
    # --------------------------------------------------------

    rho = np.asarray(vars['rho'], dtype=float)

    vx = np.asarray(vars['vex'], dtype=float)
    vy = np.asarray(vars['vey'], dtype=float)
    vz = np.asarray(vars['vez'], dtype=float)

    Bx = np.asarray(vars['Bx'], dtype=float)
    By = np.asarray(vars['By'], dtype=float)
    Bz = np.asarray(vars['Bz'], dtype=float)

    nx, ny, nz = rho.shape
    N = nx * ny * nz

    if np.any(rho < 0):
        raise ValueError("Density must be non-negative.")

    # --------------------------------------------------------
    # Spatial resolution and wavenumbers
    # --------------------------------------------------------

    # Assumes a uniform cubic domain
    grid = vars['grid']

    dx = np.mean(np.diff(grid[:, 0, 0]))

    if not np.allclose(np.diff(grid[:, 0, 0]), dx):
        raise ValueError("Grid must be uniformly spaced.")

    if not (nx == ny == nz):
        raise ValueError("This implementation assumes a cubic domain.")

    L = nx * dx

    # Wavenumber components
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dx)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=dx)

    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')

    k_mag = np.sqrt(KX**2 + KY**2 + KZ**2)

    # Fundamental and Nyquist wavenumbers
    dk = 2.0 * np.pi / L
    k_nyquist = np.pi / dx

    # --------------------------------------------------------
    # Density-weighted velocity
    # --------------------------------------------------------

    ux = np.sqrt(rho) * vx
    uy = np.sqrt(rho) * vy
    uz = np.sqrt(rho) * vz

    # --------------------------------------------------------
    # Remove mean fields
    # --------------------------------------------------------

    if remove_mean:

        # Remove mean density-weighted velocity
        ux -= np.mean(ux)
        uy -= np.mean(uy)
        uz -= np.mean(uz)

        # Remove mean magnetic field
        Bx = Bx - np.mean(Bx)
        By = By - np.mean(By)
        Bz = Bz - np.mean(Bz)

    # --------------------------------------------------------
    # Fourier transforms
    # --------------------------------------------------------

    # Normalize FFTs by total number of cells
    uhat_x = np.fft.fftn(ux) / N
    uhat_y = np.fft.fftn(uy) / N
    uhat_z = np.fft.fftn(uz) / N

    Bhat_x = np.fft.fftn(Bx) / N
    Bhat_y = np.fft.fftn(By) / N
    Bhat_z = np.fft.fftn(Bz) / N

    # --------------------------------------------------------
    # Energy density in Fourier space
    # --------------------------------------------------------

    Ekin_k = 0.5 * (np.abs(uhat_x)**2 + np.abs(uhat_y)**2 + np.abs(uhat_z)**2)

    Emag_k = 0.5 * (np.abs(Bhat_x)**2 + np.abs(Bhat_y)**2 + np.abs(Bhat_z)**2)

    # --------------------------------------------------------
    # Spherical shell integration
    # --------------------------------------------------------

    # Assign Fourier modes to radial wavenumber shells
    k_bins = np.floor(k_mag / dk + 0.5).astype(int)

    # Only retain fully resolved spherical shells
    # The outer edge of each shell must lie within k_Nyquist
    max_shell = int(np.floor(k_nyquist / dk - 0.5))

    valid = k_bins <= max_shell

    k_bins_valid = k_bins[valid]

    # Sum energy within each shell
    Ekin_spectrum = np.bincount(k_bins_valid, weights=Ekin_k[valid], minlength=max_shell + 1)

    Emag_spectrum = np.bincount(k_bins_valid, weights=Emag_k[valid], minlength=max_shell + 1)

    # Number of Fourier modes per shell
    mode_counts = np.bincount(k_bins_valid, minlength=max_shell + 1)

    # Shell centers
    k = np.arange(max_shell + 1) * dk

    # Exclude k = 0
    k = k[1:]
    Ekin_spectrum = Ekin_spectrum[1:]
    Emag_spectrum = Emag_spectrum[1:]
    mode_counts = mode_counts[1:]

    # --------------------------------------------------------
    # Parseval validation
    # --------------------------------------------------------

    # Real-space fluctuation energies
    Ekin_real = 0.5 * np.mean(ux**2 + uy**2 + uz**2)

    Emag_real = 0.5 * np.mean(Bx**2 + By**2 + Bz**2)

    # Spectral energies
    Ekin_spectral = np.sum(Ekin_spectrum)
    Emag_spectral = np.sum(Emag_spectrum)

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(width_full, width_col), dpi=300)

    ax.loglog(
        k,
        Ekin_spectrum,
        label=r'$E_{\mathrm{kin}}(k)$',
        linewidth=1.5,
        color=tol_col[3],
        linestyle=line_styles[0],
    )

    ax.loglog(
        k,
        Emag_spectrum,
        label=r'$E_{\mathrm{mag}}(k)$',
        linewidth=1.5,
        color=tol_col[3],
        linestyle=line_styles[1],
    )

    # --------------------------------------------------------
    # Kolmogorov reference slope (optional)
    # --------------------------------------------------------

    if show_reference:

        # Anchor reference to kinetic spectrum
        # near the middle of the resolved wavenumber range
        k_ref = k[len(k) // 2]
        E_ref = Ekin_spectrum[len(k) // 2]

        k_line = np.array([k[0], k[-1]])

        E_line = E_ref * (k_line / k_ref)**(-5.0 / 3.0)

        ax.loglog(
            k_line,
            E_line,
            color='black',
            linestyle=':',
            linewidth=1.0,
            label=r'$k^{-5/3}$'
        )

    # --------------------------------------------------------
    # Labels and formatting
    # --------------------------------------------------------

    ax.set_xlabel(r'wavenumber $k$', fontsize=10)
    ax.set_ylabel(r'Energy Spectrum', fontsize=10)

    ax.set_title(
        f'{title} at t = {vars["t"]:.2f}',
        fontsize=12
    )

    ax.tick_params(axis='both', labelsize=9)

    ax.legend(fontsize=9)

    ax.grid(True, which='both', color='whitesmoke')

    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # Return results
    # --------------------------------------------------------

    return {
        'k': k,
        'Ekin': Ekin_spectrum,
        'Emag': Emag_spectrum,
        'mode_counts': mode_counts,
        'Ekin_real': Ekin_real,
        'Emag_real': Emag_real,
        'Ekin_spectral': Ekin_spectral,
        'Emag_spectral': Emag_spectral,
        'dk': dk,
        'k_nyquist': k_nyquist,
    }
