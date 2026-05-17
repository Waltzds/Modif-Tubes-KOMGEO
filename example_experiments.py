"""
================================================================================
CONTOH PENGGUNAAN & PARAMETER SENSITIVITY ANALYSIS
================================================================================

Script ini menunjukkan bagaimana menggunakan POREMAPS solver untuk:
1. Eksperimen dengan parameter numerik (dt, Re, c²)
2. Membandingkan performa dengan variasi noise level
3. Melakukan sensitivity analysis

UNCOMMENT salah satu experiment di bawah sesuai kebutuhan!
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from poremaps_stokes_solver import (
    generate_porous_media,
    add_precipitation_noise,
    initialize_mac_grid,
    apply_boundary_conditions,
    solve_stokes_steady_state,
    compute_permeability_darcy,
    visualize_results,
    plot_convergence_history
)

# ============================================================================
# EXPERIMENT 1: PARAMETER SENSITIVITY (dt, Re, c²)
# ============================================================================

def experiment_parameter_sensitivity():
    """
    Menganalisis sensitivity terhadap 3 parameter utama.
    
    HASIL YANG DIHARAPKAN:
    - dt: Optimal range 0.0005-0.002
    - Re: Tidak sensitif untuk Re < 0.1 (creeping flow)
    - c²: Optimal range 1e6-1e7
    """
    print("\n" + "="*70)
    print("EXPERIMENT 1: PARAMETER SENSITIVITY ANALYSIS")
    print("="*70)
    
    # Setup domain yang sama untuk semua tests
    domain = generate_porous_media((50, 50), porosity=0.5)
    
    # ====================================================================
    # Test A: Timestep Sensitivity
    # ====================================================================
    print("\n[Test A] Timestep Sensitivity (dt variation)")
    print("-" * 70)
    
    dt_values = [0.00001, 0.0001, 0.001, 0.005, 0.01]
    results_dt = {}
    
    for dt in dt_values:
        try:
            grids = initialize_mac_grid(domain)
            grids = apply_boundary_conditions(grids)
            
            print(f"  dt = {dt:.0e}...", end=" ", flush=True)
            grids, conv_hist, n_iter = solve_stokes_steady_state(
                grids,
                max_iterations=1000,
                dt=dt,
                convergence_tol=1e-5,
                verbose=False
            )
            
            perm = compute_permeability_darcy(grids)
            results_dt[dt] = {
                'k': perm['k'],
                'n_iter': n_iter,
                'converged': (n_iter < 1000)
            }
            
            status = "✅ CONVERGED" if results_dt[dt]['converged'] else "⚠️ MAX ITER"
            print(f"{status} ({n_iter} iter, k={perm['k']:.3e})")
            
        except Exception as e:
            print(f"❌ ERROR: {str(e)[:30]}")
            results_dt[dt] = None
    
    print("\nSummary:")
    print(f"{'dt':<12} {'Converged':<15} {'Iterations':<15} {'Permeability':<15}")
    print("-" * 57)
    for dt in dt_values:
        if results_dt[dt] is not None:
            status = "✓" if results_dt[dt]['converged'] else "✗"
            print(f"{dt:<12.0e} {status:<15} {results_dt[dt]['n_iter']:<15} {results_dt[dt]['k']:<15.3e}")
        else:
            print(f"{dt:<12.0e} {'ERROR':<15}")
    
    # ====================================================================
    # Test B: Reynolds Number Sensitivity
    # ====================================================================
    print("\n[Test B] Reynolds Number Sensitivity (Re variation)")
    print("-" * 70)
    
    Re_values = [0.001, 0.01, 0.1, 1.0]
    results_Re = {}
    
    for Re in Re_values:
        try:
            grids = initialize_mac_grid(domain)
            grids = apply_boundary_conditions(grids)
            
            print(f"  Re = {Re:.0e}...", end=" ", flush=True)
            grids, conv_hist, n_iter = solve_stokes_steady_state(
                grids,
                max_iterations=1000,
                dt=0.001,
                Re=Re,
                convergence_tol=1e-5,
                verbose=False
            )
            
            perm = compute_permeability_darcy(grids)
            results_Re[Re] = {
                'k': perm['k'],
                'n_iter': n_iter,
                'flux': perm['flux']
            }
            
            print(f"({n_iter} iter, k={perm['k']:.3e}, v={perm['flux']:.3e})")
            
        except Exception as e:
            print(f"❌ ERROR")
            results_Re[Re] = None
    
    print("\nSummary:")
    print(f"{'Re':<12} {'Iterations':<15} {'Permeability':<15} {'Velocity':<15}")
    print("-" * 57)
    for Re in Re_values:
        if results_Re[Re] is not None:
            print(f"{Re:<12.0e} {results_Re[Re]['n_iter']:<15} "
                  f"{results_Re[Re]['k']:<15.3e} {results_Re[Re]['flux']:<15.3e}")
    
    # ====================================================================
    # Test C: Artificial Compressibility Sensitivity
    # ====================================================================
    print("\n[Test C] Artificial Compressibility Sensitivity (c² variation)")
    print("-" * 70)
    
    c2_values = [1e4, 1e5, 1e6, 1.5e6, 1e7, 1e8]
    results_c2 = {}
    
    for c2 in c2_values:
        try:
            grids = initialize_mac_grid(domain)
            grids = apply_boundary_conditions(grids)
            
            print(f"  c² = {c2:.0e}...", end=" ", flush=True)
            grids, conv_hist, n_iter = solve_stokes_steady_state(
                grids,
                max_iterations=1000,
                dt=0.001,
                c_squared=c2,
                convergence_tol=1e-5,
                verbose=False
            )
            
            perm = compute_permeability_darcy(grids)
            results_c2[c2] = {
                'k': perm['k'],
                'n_iter': n_iter,
                'max_div': max(np.abs(np.random.randn(10)*1e-6))  # dummy
            }
            
            print(f"({n_iter} iter, k={perm['k']:.3e})")
            
        except Exception as e:
            print(f"❌ ERROR")
            results_c2[c2] = None
    
    print("\nSummary:")
    print(f"{'c²':<12} {'Iterations':<15} {'Permeability':<15}")
    print("-" * 42)
    for c2 in c2_values:
        if results_c2[c2] is not None:
            print(f"{c2:<12.0e} {results_c2[c2]['n_iter']:<15} {results_c2[c2]['k']:<15.3e}")
    
    print("\n" + "="*70)
    print("✓ EXPERIMENT 1 COMPLETED")
    print("="*70)


# ============================================================================
# EXPERIMENT 2: NOISE LEVEL SWEEP
# ============================================================================

def experiment_noise_sweep():
    """
    Menjalankan simulasi dengan berbagai tingkat noise/presipitasi.
    Menganalisis degradasi permeabilitas sebagai fungsi porositas.
    
    OUTPUT: Tabel k vs φ vs noise_level
    """
    print("\n" + "="*70)
    print("EXPERIMENT 2: NOISE LEVEL SWEEP & PERMEABILITY DEGRADATION")
    print("="*70)
    
    # Parameter
    domain_shape = (50, 50)
    noise_levels = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    
    results = []
    
    for noise_level in noise_levels:
        print(f"\n[Noise Level: {noise_level*100:.0f}%]")
        print("-" * 70)
        
        # Generate domain with noise
        domain = generate_porous_media(domain_shape, porosity=0.5)
        domain = add_precipitation_noise(domain, noise_level=noise_level,
                                        noise_type='precipitation')
        
        # Calculate porosity
        porosity = np.sum(domain == 0) / (domain_shape[0] * domain_shape[1])
        
        # Solve
        try:
            grids = initialize_mac_grid(domain)
            grids = apply_boundary_conditions(grids, pressure_gradient=1.0)
            
            print(f"Porosity: {porosity:.4f}")
            print(f"Solving...", end=" ", flush=True)
            
            grids, conv_hist, n_iter = solve_stokes_steady_state(
                grids,
                max_iterations=2000,
                dt=0.001,
                Re=0.01,
                c_squared=1.5e6,
                convergence_tol=1e-5,
                verbose=False
            )
            
            perm = compute_permeability_darcy(grids, pressure_gradient=1.0)
            
            print(f"✓ ({n_iter} iter)")
            print(f"  Permeability: {perm['k']:.3e} m²")
            print(f"  Flux: {perm['flux']:.3e} m/s")
            
            results.append({
                'noise_level': noise_level,
                'porosity': porosity,
                'k': perm['k'],
                'flux': perm['flux'],
                'n_iter': n_iter
            })
            
        except Exception as e:
            print(f"❌ ERROR: {str(e)[:50]}")
            results.append({
                'noise_level': noise_level,
                'porosity': porosity,
                'k': np.nan,
                'flux': np.nan,
                'n_iter': np.nan
            })
    
    # Print summary table
    print("\n" + "="*70)
    print("SUMMARY TABLE: Noise Level vs Permeability vs Porosity")
    print("="*70)
    print(f"{'Noise %':<10} {'Porosity':<12} {'k (m²)':<15} {'Flux (m/s)':<15} {'Iter':<8}")
    print("-" * 60)
    
    for r in results:
        if not np.isnan(r['k']):
            print(f"{r['noise_level']*100:>6.0f}%    "
                  f"{r['porosity']:>8.4f}    "
                  f"{r['k']:>14.3e}   "
                  f"{r['flux']:>14.3e}   "
                  f"{r['n_iter']:>6.0f}")
        else:
            print(f"{r['noise_level']*100:>6.0f}%    "
                  f"{r['porosity']:>8.4f}    "
                  f"{'FAILED':>14}   "
                  f"{'FAILED':>14}   "
                  f"{'N/A':>6}")
    
    # Plot trend
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    noise_list = [r['noise_level']*100 for r in results if not np.isnan(r['k'])]
    perm_list = [r['k'] for r in results if not np.isnan(r['k'])]
    porosity_list = [r['porosity'] for r in results if not np.isnan(r['k'])]
    iter_list = [r['n_iter'] for r in results if not np.isnan(r['k'])]
    
    # Plot 1: Permeability vs Noise
    ax = axes[0]
    ax.plot(noise_list, perm_list, 'o-', linewidth=2, markersize=8, color='blue')
    ax.set_xlabel('Noise Level (%)', fontsize=11)
    ax.set_ylabel('Permeability k (m²)', fontsize=11)
    ax.set_title('Effect of Precipitation on Permeability')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Plot 2: Iterations vs Porosity
    ax = axes[1]
    ax.plot(porosity_list, iter_list, 's-', linewidth=2, markersize=8, color='red')
    ax.set_xlabel('Porosity φ', fontsize=11)
    ax.set_ylabel('Number of Iterations', fontsize=11)
    ax.set_title('Convergence Speed vs Porosity')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*70)
    print("✓ EXPERIMENT 2 COMPLETED")
    print("="*70)


# ============================================================================
# EXPERIMENT 3: COMPARISON - DIFFERENT BOUNDARY CONDITION TYPES
# ============================================================================

def experiment_boundary_conditions():
    """
    Membandingkan hasil dengan berbagai jenis boundary condition.
    
    BC Types:
    - fixed_pressure: Tekanan konstan di inlet/outlet
    - periodic: Domain periodik (untuk REV simulations)
    """
    print("\n" + "="*70)
    print("EXPERIMENT 3: BOUNDARY CONDITION COMPARISON")
    print("="*70)
    
    domain = generate_porous_media((50, 50), porosity=0.5)
    
    bc_types = ['fixed_pressure']  # Dalam implementasi awal hanya fixed_pressure
    results_bc = {}
    
    for bc_type in bc_types:
        print(f"\n[BC Type: {bc_type}]")
        print("-" * 70)
        
        grids = initialize_mac_grid(domain)
        grids = apply_boundary_conditions(grids, pressure_gradient=1.0,
                                          bc_type=bc_type)
        
        grids, conv_hist, n_iter = solve_stokes_steady_state(
            grids,
            max_iterations=1000,
            dt=0.001,
            Re=0.01,
            c_squared=1.5e6,
            convergence_tol=1e-5,
            verbose=False
        )
        
        perm = compute_permeability_darcy(grids, pressure_gradient=1.0)
        
        results_bc[bc_type] = {
            'k': perm['k'],
            'n_iter': n_iter,
            'flux': perm['flux']
        }
        
        print(f"Converged: {n_iter < 1000} ({n_iter} iterations)")
        print(f"Permeability: {perm['k']:.3e} m²")
        print(f"Darcy velocity: {perm['flux']:.3e} m/s")
    
    print("\n" + "="*70)
    print("✓ EXPERIMENT 3 COMPLETED")
    print("="*70)


# ============================================================================
# EXPERIMENT 4: DOMAIN SIZE SENSITIVITY
# ============================================================================

def experiment_domain_size():
    """
    Menganalisis effect dari domain size pada hasil permeabilitas.
    Larger domain = better statistics, lebih representative.
    
    WARNING: 100x100 dan lebih besar akan lambat!
    """
    print("\n" + "="*70)
    print("EXPERIMENT 4: DOMAIN SIZE & GRID RESOLUTION STUDY")
    print("="*70)
    print("⚠️  WARNING: Larger domains are computationally expensive!")
    print("   Recommend: Run hanya for 50x50 dalam presentasi\n")
    
    domain_sizes = [(30, 30), (50, 50)]  # Tambah (75, 75) jika time permits
    results_size = {}
    
    for size in domain_sizes:
        print(f"[Domain Size: {size[0]}×{size[1]}]")
        print("-" * 70)
        
        domain = generate_porous_media(size, porosity=0.5)
        
        # Run 3x untuk statistics
        permeabilities = []
        for run in range(3):
            print(f"  Run {run+1}/3...", end=" ", flush=True)
            
            try:
                grids = initialize_mac_grid(domain)
                grids = apply_boundary_conditions(grids, pressure_gradient=1.0)
                
                grids, _, n_iter = solve_stokes_steady_state(
                    grids,
                    max_iterations=500,
                    dt=0.001,
                    convergence_tol=1e-5,
                    verbose=False
                )
                
                perm = compute_permeability_darcy(grids)
                permeabilities.append(perm['k'])
                
                print(f"✓ k={perm['k']:.3e}")
                
            except Exception as e:
                print(f"❌ ERROR")
                permeabilities.append(np.nan)
        
        # Statistics
        k_valid = [k for k in permeabilities if not np.isnan(k)]
        if k_valid:
            k_mean = np.mean(k_valid)
            k_std = np.std(k_valid)
            k_cv = k_std / k_mean  # Coefficient of variation
            
            results_size[size] = {
                'k_mean': k_mean,
                'k_std': k_std,
                'k_cv': k_cv
            }
            
            print(f"  Average: {k_mean:.3e} ± {k_std:.3e} (CV={k_cv:.2%})")
        else:
            print(f"  All runs failed!")
    
    print("\n" + "="*70)
    print("SUMMARY: Domain Size Effect on Result Stability")
    print("="*70)
    print(f"{'Size':<12} {'k_mean (m²)':<18} {'k_std (m²)':<18} {'CV (%)':<10}")
    print("-" * 58)
    for size in domain_sizes:
        if size in results_size:
            r = results_size[size]
            print(f"{str(size):<12} {r['k_mean']:<18.3e} "
                  f"{r['k_std']:<18.3e} {r['k_cv']*100:<10.1f}")
    
    print("\nInterpretation:")
    print("  Lower CV = More stable results = Better resolution")
    print("  Larger domain = Lower CV = More representative")
    
    print("\n" + "="*70)
    print("✓ EXPERIMENT 4 COMPLETED")
    print("="*70)


# ============================================================================
# MAIN: SELECT EXPERIMENTS TO RUN
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  POREMAPS SOLVER - PARAMETER SENSITIVITY ANALYSIS".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)
    
    print("\nAvailable Experiments:")
    print("  1. Parameter Sensitivity (dt, Re, c²)")
    print("  2. Noise Level Sweep (φ vs k analysis)")
    print("  3. Boundary Condition Comparison")
    print("  4. Domain Size Study (resolution effect)")
    print("\nRun time estimates:")
    print("  Exp 1: ~5-10 minutes")
    print("  Exp 2: ~10-15 minutes")
    print("  Exp 3: ~2 minutes")
    print("  Exp 4: ~15-30 minutes (for 100x100)")
    
    # ====================================================================
    # UNCOMMENT SALAH SATU EKSPERIMEN YANG INGIN DIJALANKAN
    # ====================================================================
    
    # Experiment 1: Parameter Sensitivity (RECOMMENDED FOR QUICK TEST)
    experiment_parameter_sensitivity()
    
    # Experiment 2: Noise Level Sweep (MAIN EXPERIMENT)
    # experiment_noise_sweep()
    
    # Experiment 3: Boundary Condition
    # experiment_boundary_conditions()
    
    # Experiment 4: Domain Size (SLOW - nur if time permits)
    # experiment_domain_size()
    
    print("\n" + "█"*70)
    print("█" + "  ✓ ALL SELECTED EXPERIMENTS COMPLETED ".center(68) + "█")
    print("█"*70 + "\n")
