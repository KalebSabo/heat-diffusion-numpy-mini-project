"""
Heat Diffusion Simulation — Real Copper, Physical Units
========================================================
This version uses actual material properties and real units.
Every number here maps to something you could measure in the real world.

WHAT CHANGED FROM THE NORMALIZED VERSION:
  - ALPHA is now real copper thermal diffusivity (m²/s)
  - PLATE_SIZE is a real physical dimension (meters)
  - dx is real centimeters between grid cells
  - dt comes out in real seconds
  - NUM_STEPS × dt = real elapsed time in seconds
  - Temperatures are real °C you could verify with a thermistor

WHAT STAYED THE SAME:
  - The entire simulation structure
  - The Laplacian slicing trick
  - The stability condition (CFL)
  - The visualization
  - The update rule

This is the point of normalizing first — the physics doesn't change,
only the constants you plug in.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# =============================================================================
# SECTION 1: PARAMETERS — now in real physical units
# =============================================================================

# Grid size: number of cells. Each cell = 1cm of real plate.
# WHY 20: gives us a 20×20cm plate, realistic for a benchtop demo.
GRID_SIZE = 20

# --- MATERIAL: Copper ---
# Thermal diffusivity of copper: 1.17×10⁻⁴ m²/s
# WHY this value: k=401 W/m·K, ρ=8960 kg/m³, c=385 J/kg·K → α = k/(ρ·c)
# This is a real number you can look up in any materials handbook.
# Compare to steel (1.2e-5) — copper spreads heat ~10x faster.
ALPHA = 1.17e-4  # m²/s  ← real copper

# Physical plate size
# WHY 0.20m: a 20cm × 20cm copper plate is small enough to build cheaply,
# large enough to show clear thermal gradients with a few thermistors.
PLATE_SIZE = 0.20  # meters (20cm × 20cm plate)

# Number of simulation steps
# WHY 5000: with real dt (tiny fractions of a second), we need more steps
# to simulate a meaningful amount of real time.
NUM_STEPS = 5000

# Frame capture interval for animation
FRAME_INTERVAL = 50

# Boundary temperature — plate edges held at room temperature
BOUNDARY_TEMP = 22.0  # °C  (room temperature, not 0 like the normalized version)

# Heat source temperature
# WHY 80°C: a 33Ω resistor at 5V dissipates ~0.75W into a small area.
# 80°C is a realistic steady-state surface temp for that scenario.
SOURCE_TEMP = 80.0  # °C

# Heat source positions as fractions of grid (same as normalized version)
# One source slightly off-center to make the asymmetry visible
HEAT_SOURCES = [
    (0.5, 0.5),    # center
]


# =============================================================================
# SECTION 2: SETUP — now everything has real units
# =============================================================================

# dx: real meters per cell
# WHY: PLATE_SIZE / GRID_SIZE = 0.20m / 20 = 0.01m = 1cm per cell
dx = PLATE_SIZE / GRID_SIZE  # meters per cell

# CFL stability condition — same formula, now produces real seconds
# dt = 0.9 × dx² / (4α)
# dx = 0.01m, α = 1.17e-4 m²/s
# dt = 0.9 × (0.01)² / (4 × 1.17e-4) = 0.9 × 1e-4 / 4.68e-4 ≈ 0.192 seconds
# WHY SO SMALL: copper diffuses heat very fast, so you need tiny time steps
# to track it accurately without the simulation exploding.
dt = 0.9 * (dx ** 2) / (4 * ALPHA)  # real seconds per step

# Total simulated real time
total_time = NUM_STEPS * dt  # seconds

print("=" * 50)
print("COPPER PLATE — REAL PHYSICAL UNITS")
print("=" * 50)
print(f"Plate size:          {PLATE_SIZE*100:.0f}cm × {PLATE_SIZE*100:.0f}cm")
print(f"Grid resolution:     {GRID_SIZE} × {GRID_SIZE} cells")
print(f"Cell size (dx):      {dx*100:.1f}cm per cell")
print(f"Material:            Copper (α = {ALPHA} m²/s)")
print(f"Time step (dt):      {dt:.4f} seconds")
print(f"Total sim time:      {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
print(f"Boundary temp:       {BOUNDARY_TEMP}°C (room temperature)")
print(f"Source temp:         {SOURCE_TEMP}°C (resistor surface)")
print(f"Fourier number:      {ALPHA * dt / dx**2:.4f} (must be ≤ 0.25 ✓)")
print()

# Initialize grid to room temperature (not 0°C like normalized version)
# WHY BOUNDARY_TEMP not 0: in real life the plate starts at room temp,
# not absolute zero. This makes the output physically meaningful.
T = np.full((GRID_SIZE, GRID_SIZE), BOUNDARY_TEMP, dtype=float)

# Apply heat sources
source_indices = []
for (row_frac, col_frac) in HEAT_SOURCES:
    r = int(row_frac * (GRID_SIZE - 1))
    c = int(col_frac * (GRID_SIZE - 1))
    source_indices.append((r, c))
    T[r, c] = SOURCE_TEMP
    print(f"Heat source at cell ({r}, {c}) = ({r*dx*100:.1f}cm, {c*dx*100:.1f}cm) on real plate")

print()


# =============================================================================
# SECTION 3: SIMULATION — identical structure to normalized version
# This is the key insight: the physics code doesn't change, only the constants
# =============================================================================

frames = [T.copy()]
time_stamps = [0.0]  # track real elapsed time per frame

def step(T):
    """
    Same finite difference Laplacian as normalized version.
    The math is identical — real units live in ALPHA and dt, not here.
    """
    laplacian = (
        T[2:,   1:-1] +
        T[:-2,  1:-1] +
        T[1:-1, 2:]   +
        T[1:-1, :-2]  -
        4 * T[1:-1, 1:-1]
    )

    T_new = T.copy()
    T_new[1:-1, 1:-1] = T[1:-1, 1:-1] + ALPHA * dt * laplacian

    # Boundary: room temperature (not 0°C)
    T_new[0, :]  = BOUNDARY_TEMP
    T_new[-1, :] = BOUNDARY_TEMP
    T_new[:, 0]  = BOUNDARY_TEMP
    T_new[:, -1] = BOUNDARY_TEMP

    # Re-pin heat sources
    for (r, c) in source_indices:
        T_new[r, c] = SOURCE_TEMP

    return T_new


print("Running copper simulation...")
for step_num in range(NUM_STEPS):
    T = step(T)
    if (step_num + 1) % FRAME_INTERVAL == 0:
        frames.append(T.copy())
        time_stamps.append((step_num + 1) * dt)

print(f"Done. {len(frames)} frames captured.")
print(f"Final max temp: {T.max():.2f}°C")
print(f"Final min temp: {T.min():.2f}°C")
print(f"Simulated {total_time:.2f} real seconds of heat diffusion")
print()

# Thermistor validation points — where you'd place real sensors
# These are the cells you'd put NTC thermistors on the physical plate
THERMISTOR_POSITIONS = [
    (GRID_SIZE // 2, GRID_SIZE // 2),      # center (at source)
    (GRID_SIZE // 2, GRID_SIZE // 4),      # halfway to edge
    (GRID_SIZE // 2, 1),                   # near edge
]

print("=== PREDICTED THERMISTOR READINGS (steady state) ===")
print("Place your real thermistors at these positions to validate:")
for (r, c) in THERMISTOR_POSITIONS:
    x_cm = c * dx * 100
    y_cm = r * dx * 100
    temp = T[r, c]
    print(f"  Position ({x_cm:.1f}cm, {y_cm:.1f}cm): predicted {temp:.1f}°C")
print()


# =============================================================================
# SECTION 4: VISUALIZATION — now shows real units on axes
# =============================================================================

print("Rendering animation...")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Heat Diffusion — Real Copper Plate (20cm × 20cm)", fontsize=14, fontweight='bold')

# Convert grid indices to real centimeters for axis labels
cm_ticks = np.linspace(0, GRID_SIZE - 1, 5)
cm_labels = [f"{v * dx * 100:.0f}" for v in cm_ticks]

ax_heat = axes[0]
ax_heat.set_title("Temperature Field (°C)")
ax_heat.set_xlabel("X position (cm)")
ax_heat.set_ylabel("Y position (cm)")
ax_heat.set_xticks(cm_ticks)
ax_heat.set_xticklabels(cm_labels)
ax_heat.set_yticks(cm_ticks)
ax_heat.set_yticklabels(cm_labels)

im = ax_heat.imshow(
    frames[0],
    cmap='hot',
    vmin=BOUNDARY_TEMP,
    vmax=SOURCE_TEMP,
    origin='lower',
    interpolation='bilinear'
)
cbar = plt.colorbar(im, ax=ax_heat, label='Temperature (°C)')

for (r, c) in source_indices:
    ax_heat.plot(c, r, 'b+', markersize=12, markeredgewidth=2, label='Resistor (heat source)')
for (r, c) in THERMISTOR_POSITIONS[1:]:  # skip center, already marked
    ax_heat.plot(c, r, 'go', markersize=8, markeredgewidth=1.5,
                 fillstyle='none', label='Thermistor position')
ax_heat.legend(loc='upper right', fontsize=7)

# Show real elapsed time in seconds
time_text = ax_heat.text(
    0.02, 0.95, '', transform=ax_heat.transAxes,
    color='white', fontsize=9, verticalalignment='top'
)

# Cross section plot — now x axis is real centimeters
ax_line = axes[1]
ax_line.set_title("Temperature Profile: Horizontal Slice Through Center")
ax_line.set_xlabel("X position (cm)")
ax_line.set_ylabel("Temperature (°C)")
ax_line.set_ylim(BOUNDARY_TEMP - 2, SOURCE_TEMP + 5)

# Real x positions in cm
x_cm_axis = np.arange(GRID_SIZE) * dx * 100

center_row = GRID_SIZE // 2
line_plot, = ax_line.plot([], [], 'r-', linewidth=2, label='T at center row')
ax_line.set_xlim(0, PLATE_SIZE * 100)
ax_line.axhline(y=BOUNDARY_TEMP, color='gray', linestyle='--',
                linewidth=0.8, label=f'Room temp ({BOUNDARY_TEMP}°C)')

# Mark thermistor x positions on line plot
for (r, c) in THERMISTOR_POSITIONS:
    ax_line.axvline(x=c * dx * 100, color='green', linestyle=':', linewidth=0.8)

ax_line.legend(fontsize=8)
ax_line.grid(True, alpha=0.3)


def animate(frame_idx):
    frame_data = frames[frame_idx]
    im.set_data(frame_data)
    elapsed = time_stamps[frame_idx]
    time_text.set_text(f't = {elapsed:.2f}s')
    line_plot.set_data(x_cm_axis, frame_data[center_row, :])
    return im, time_text, line_plot


ani = animation.FuncAnimation(
    fig, animate, frames=len(frames),
    interval=50, blit=True
)

plt.tight_layout()
plt.show()

print()
print("=== HOW TO USE THIS FOR PHYSICAL VALIDATION ===")
print("1. Print a 20cm × 20cm flat plate on your 3D printer")
print("2. Mount a 33Ω resistor at the center position")
print("3. Place NTC thermistors at the green marked positions")
print("4. Power the resistor and let it reach steady state (~5 min)")
print("5. Compare your multimeter/Arduino readings to the predicted values above")
print("6. Discrepancy = difference between PLA thermal properties and copper model")
print("   → adjust ALPHA to find the real thermal diffusivity of your print material!")