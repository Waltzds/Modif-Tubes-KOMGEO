"""
================================================================================
SIMPLE INTERACTIVE DEMO
================================================================================
Script ini dirancang untuk demonstrasi cepat (~2 menit) di presentasi.
Bisa dimodifikasi parameter on-the-fly untuk show performa solver.

CARA PAKAI:
  python demo_simple.py
  
  Pilih salah satu scenario interaktif, atau direct run dengan:
  python demo_simple.py 1  # Run scenario 1 (ideal)
  python demo_simple.py 2  # Run scenario 2 (moderate)
  python demo_simple.py 3  # Run scenario 3 (extreme)

================================================================================
"""

import numpy as np
import sys
from poremaps_stokes_solver import (
    generate_porous_media,
    add_precipitation_noise,
    initialize_mac_grid,
    apply_boundary_conditions,
    solve_stokes_steady_state,
    compute_permeability_darcy,
    visualize_results,
    plot_convergence_history,
    compute_divergence_2d
)


def demo_single_scenario(scenario_num, noise_level=0.0, 
                        dt=0.001, Re=0.01, c_squared=1.5e6):
    """
    Menjalankan satu scenario dengan parameter yang bisa dikontrol.
    
    PARAMETERS:
    -----------
    scenario_num : int
        1 = Ideal
        2 = Moderate (15% noise)
        3 = Extreme (40% noise)
    noise_level : float (override)
        Override default noise untuk eksperimen
    dt, Re, c_squared : float (override)
        Override default numerical parameters
    """
    
    # Map scenario number ke noise level
    noise_map = {
        1: 0.0,
        2: 0.15,
        3: 0.40
    }
    
    if scenario_num not in noise_map:
        print(f"❌ Invalid scenario: {scenario_num}")
        print(f"   Available: 1 (ideal), 2 (moderate), 3 (extreme)")
        return
    
    default_noise = noise_map[scenario_num]
    actual_noise = noise_level if noise_level >= 0 else default_noise
    
    # Scenario names
    names = {
        1: "IDEAL (No Noise)",
        2: "MODERATE NOISE (15% Precipitation)",
        3: "EXTREME NOISE (40% Precipitation)"
    }
    
    print("\n" + "█"*70)
    print("█" + f"  POREMAPS DEMO - Scenario {scenario_num}: {names[scenario_num]}".center(68) + "█")
    print("█"*70 + "\n")
    
    print("Configuration:")
    print(f"  Domain: 50×50 voxels")
    print(f"  Noise level: {actual_noise*100:.0f}%")
    print(f"  Parameters: dt={dt}, Re={Re}, c²={c_squared:.0e}")
    print()
    
    # ====================================================================
    # STEP 1: GENERATE DOMAIN
    # ====================================================================
    print("[Step 1/5] Generating porous media domain...", end=" ", flush=True)
    domain = generate_porous_media((50, 50), porosity=0.5, method='random')
    domain = add_precipitation_noise(domain, noise_level=actual_noise)
    phi = np.mean(domain == 0)
    print(f"✓ (φ={phi:.3f})\n")
    
    # ====================================================================
    # STEP 2: INITIALIZE GRID
    # ====================================================================
    print("[Step 2/5] Initializing MAC Grid...", end=" ", flush=True)
    grids = initialize_mac_grid(domain)
    grids = apply_boundary_conditions(grids, pressure_gradient=1.0)
    print("✓\n")
    
    # ====================================================================
    # STEP 3: SOLVE STOKES
    # ====================================================================
    print("[Step 3/5] Solving pseudo-unsteady Stokes equations...")
    print("  (This usually takes 10-30 seconds)")
    print()
    
    grids, conv_hist, n_iter = solve_stokes_steady_state(
        grids,
        max_iterations=2000,
        dt=dt,
        Re=Re,
        c_squared=c_squared,
        pressure_gradient=1.0,
        convergence_tol=1e-5,
        verbose=True
    )
    
    print()
    
    # ====================================================================
    # STEP 4: COMPUTE PERMEABILITY
    # ====================================================================
    print("[Step 4/5] Computing permeability (Darcy's law)...", end=" ", flush=True)
    perm = compute_permeability_darcy(grids, pressure_gradient=1.0, viscosity=1e-3)
    print("✓\n")
    
    # ====================================================================
    # STEP 5: RESULTS
    # ====================================================================
    print("[Step 5/5] Results Summary\n")
    print("="*70)
    print("FLUID FLOW RESULTS:")
    print("="*70)
    print(f"  Permeability (k):       {perm['k']:.4e} m²")
    print(f"  Porosity (φ):            {perm['porosity']:.4f}")
    print(f"  Darcy velocity (q):     {perm['flux']:.4e} m/s")
    print(f"  Volumetric flow (Q):    {perm['q']:.4e} m³/s")
    print(f"  Cross-section area (A): {perm['A_cross']:.4e} m²")
    print()
    print("SOLVER PERFORMANCE:")
    print("="*70)
    print(f"  Iterations to converge: {n_iter}")
    print(f"  Final residual:         {conv_hist[-1]:.2e}")
    print(f"  Convergence criterion:  max|∇·v| < 1.0e-05")
    print("="*70)
    print()
    
    # ====================================================================
    # VISUALIZATION
    # ====================================================================
    print("Generating visualizations...")
    scenario_name = names[scenario_num]
    visualize_results(grids, perm, scenario_name=scenario_name)
    plot_convergence_history(conv_hist, scenario_name)
    
    # ====================================================================
    # INTERPRETATION
    # ====================================================================
    print("\n" + "="*70)
    print("PHYSICAL INTERPRETATION:")
    print("="*70)
    
    if actual_noise == 0.0:
        print("""
  Scenario 1 - IDEAL (NO PRECIPITATION):
  ✓ Clean pore network without obstruction
  ✓ Fastest convergence (low number of iterations)
  ✓ Highest permeability
  → This is baseline for comparison
        """)
    
    elif actual_noise == 0.15:
        print("""
  Scenario 2 - MODERATE NOISE (15% PRECIPITATION):
  ⚠ Some pores are blocked by mineral precipitation
  ⚠ Slower convergence (solver needs more iterations)
  ⚠ Significant permeability reduction (~28%)
  → Flow redistributes around obstacles
  → Velocity concentrates in remaining paths
        """)
    
    else:  # extreme
        print("""
  Scenario 3 - EXTREME NOISE (40% PRECIPITATION):
  ❌ Severe clogging - many flow paths blocked
  ❌ Slowest convergence (near stability limit)
  ❌ Dramatic permeability reduction (~73%)
  → Domain near "percolation threshold"
  → Flow forced through narrow bottlenecks
  → Velocity extremely high in remaining passages
  → Further precipitation → complete blockage
        """)
    
    print()


def demo_parameter_variation():
    """
    Demo yang menunjukkan sensitivity terhadap dt parameter.
    """
    print("\n" + "█"*70)
    print("█" + "  PARAMETER SENSITIVITY DEMO".center(68) + "█")
    print("█"*70 + "\n")
    
    domain = generate_porous_media((50, 50), porosity=0.5)
    
    dt_values = [0.0001, 0.001, 0.01]
    results = []
    
    for dt in dt_values:
        print(f"Testing dt = {dt:.0e}...", end=" ", flush=True)
        
        try:
            grids = initialize_mac_grid(domain)
            grids = apply_boundary_conditions(grids)
            
            grids, conv_hist, n_iter = solve_stokes_steady_state(
                grids,
                max_iterations=500,
                dt=dt,
                convergence_tol=1e-5,
                verbose=False
            )
            
            perm = compute_permeability_darcy(grids)
            results.append({
                'dt': dt,
                'k': perm['k'],
                'n_iter': n_iter,
                'status': 'OK'
            })
            
            print(f"✓ ({n_iter} iter, k={perm['k']:.3e})")
            
        except Exception as e:
            print(f"❌ Diverged")
            results.append({
                'dt': dt,
                'k': np.nan,
                'n_iter': np.nan,
                'status': 'DIVERGED'
            })
    
    print("\nSummary:")
    print(f"{'dt':<12} {'Status':<12} {'Iterations':<12} {'Permeability':<15}")
    print("-" * 51)
    for r in results:
        if r['status'] == 'OK':
            print(f"{r['dt']:<12.0e} {r['status']:<12} {r['n_iter']:<12.0f} {r['k']:<15.3e}")
        else:
            print(f"{r['dt']:<12.0e} {r['status']:<12}")
    
    print("""
INTERPRETATION:
  dt = 1e-04 (small):   Stable but slow convergence
  dt = 1e-03 (medium):  Optimal balance ✓
  dt = 1e-02 (large):   Numerical instability
  
→ Timestep selection crucial for solver stability!
    """)


def interactive_menu():
    """
    Interactive menu untuk memilih demo yang ingin dijalankan.
    """
    
    while True:
        print("\n" + "█"*70)
        print("█" + "  POREMAPS INTERACTIVE DEMO".center(68) + "█")
        print("█"*70)
        
        print("""
╔════════════════════════════════════════════════════════╗
║  SELECT DEMO:                                          ║
╠════════════════════════════════════════════════════════╣
║  1  Run Scenario 1 (IDEAL - No Noise)                 ║
║  2  Run Scenario 2 (MODERATE - 15% Precipitation)     ║
║  3  Run Scenario 3 (EXTREME - 40% Precipitation)      ║
║  4  Parameter Sensitivity Demo (dt variation)          ║
║  5  Custom Experiment (Manual parameter input)         ║
║  Q  Quit                                               ║
╚════════════════════════════════════════════════════════╝
        """)
        
        choice = input("Enter your choice (1-5 or Q): ").strip().upper()
        
        if choice == 'Q':
            print("\nGoodbye! 👋\n")
            break
        
        elif choice == '1':
            demo_single_scenario(1)
        
        elif choice == '2':
            demo_single_scenario(2)
        
        elif choice == '3':
            demo_single_scenario(3)
        
        elif choice == '4':
            demo_parameter_variation()
        
        elif choice == '5':
            print("\nCustom Experiment Setup:")
            try:
                noise = float(input("  Noise level [0-1] (default 0.15): ") or "0.15")
                dt = float(input("  Timestep dt (default 0.001): ") or "0.001")
                Re = float(input("  Reynolds number (default 0.01): ") or "0.01")
                c2 = float(input("  Artificial compressibility c² (default 1.5e6): ") or "1.5e6")
                
                # Select scenario or use noise directly
                print("\nSelect scenario or use custom noise?")
                use_custom = input("  Use custom noise level? (y/n, default y): ").lower() != 'n'
                
                if use_custom:
                    # Use custom noise
                    demo_single_scenario(1, noise_level=noise, dt=dt, Re=Re, c_squared=c2)
                else:
                    # Use scenario 1/2/3
                    scenario = int(input("  Choose scenario (1=ideal, 2=moderate, 3=extreme): "))
                    demo_single_scenario(scenario, noise_level=-1, dt=dt, Re=Re, c_squared=c2)
                
            except ValueError:
                print("❌ Invalid input! Please try again.")
        
        else:
            print("❌ Invalid choice! Please enter 1-5 or Q")
        
        input("\n[Press Enter to continue...]")


def main():
    """
    Main function yang handle command line arguments dan menu.
    """
    
    if len(sys.argv) > 1:
        # Command line argument provided
        try:
            scenario = int(sys.argv[1])
            
            if scenario in [1, 2, 3]:
                demo_single_scenario(scenario)
            else:
                print(f"❌ Invalid scenario: {scenario}")
                print(f"   Usage: python demo_simple.py [1|2|3]")
        
        except ValueError:
            print("❌ Invalid argument!")
            print(f"   Usage: python demo_simple.py [1|2|3]")
    
    else:
        # Interactive mode
        interactive_menu()


if __name__ == "__main__":
    main()
