# === two_level_inverter_fsmpc/pwr_conv_cont_simulator.py ===
import math
import numpy as np

# Core blocks
from inverter.inverter_behave import Inverter
from mpc_contr.mpc_contr_calc import MPCSSolver
from scenario_executor.scenario_exc import sim_executor

# For PMSM FOC use our new Load:
from load.load_dyn_cal import PMSMLoad
from current_reference.current_ref_gen import CurrentReference
from speed_ctrl.speed_controller import SpeedController
from opt_ref.mtpa import MTPA

# Plotting
import plot.plot_results as plot_results

# Performance reporting
import report.performance_report as perf_report


L_s = 8.2e-3
slower_by = 10  # outer loop slower than inner loop
def simPowerConvControlSyst(
    # --- voltage requests ---
    V_rms_req=230.0,
    show_plots=True,

    # --- control horizon & sim setup ---
    cont_horizon=2,
    t_0=0.0,
    i_a_0=0.0,
    sampling_rate=30e-6,
    sim_time=40e-2,

    # --- plant params (PMSM defaults; remain configurable) ---
    R_s=0.3, pole_pairs=3,
    L_d=L_s, L_q=L_s,
    psi_f=0.125, J=4e-3, B=1e-3, T_L=5.0,

    # --- inverter & grid/reference params ---
    V_dc=None,       # if None, derived from V_rms_req
    use_mtpa=False,   # << enable MTPA between speed PI and current refs
    omega_ref=100.0, # rad/s target (outer loop)
    use_gurobi=False,
    timelimit=0.002,
    mipgap=0.05,
    lambda_switch=0.1,
    threads=1,
):
    """
    Top-level orchestrator that builds the objects and defers the simulation loop
    to scenario_executor.sim_executor. Supports:
      - Three-phase PMSM FOC + FS-MPC
    """

    # --- Inverter DC link ---
    if V_dc is None:
        # heuristic DC link if not provided
        V_dc = V_rms_req * math.sqrt(2) * 2

    inverter = Inverter(V_dc)

    # --- MPC Solver (shared) ---
    mpc = MPCSSolver(
        cont_horizon=cont_horizon,
        lambda_switch=lambda_switch,
        use_gurobi=use_gurobi,
        timelimit=timelimit,
        mipgap=mipgap,
        threads=threads,
    )

    # --- References & PMSM (optional) ---
    currentReference = CurrentReference(sampling_rate, cont_horizon)

    # PMSM load model
    load = PMSMLoad(
        R_s=R_s, L_d=L_d, L_q=L_q, psi_f=psi_f, pole_pairs=pole_pairs,
        J=J, B=B, T_L=T_L
    )

    # Outer loop speed controller + (optional) MTPA
    speed_ctrl = SpeedController(Ts=sampling_rate*slower_by)
    mtpa = MTPA(L_d=L_d, L_q=L_q, psi_f=psi_f, pole_pairs=pole_pairs) if use_mtpa else None

    # --- initial switching warm-start ---
    s0 = [(True, True, True)] * cont_horizon

    # --- run scenario executor (single loop owner) ---
    results = sim_executor(
        load=load,
        inverter=inverter,
        mpc=mpc,
        currentReference=currentReference,
        s0=s0,
        t_0=t_0,
        i_a_0=i_a_0,
        sampling_rate=sampling_rate,
        sim_time=sim_time,
        slower_by=slower_by,
        # PMSM/FOC optional blocks:
        speed_controller=speed_ctrl,
        mtpa=mtpa,
        omega_ref=omega_ref)

    # Unpack and make plots similar to your earlier style
    s_traj, (i_a_traj, i_b_traj, i_c_traj), (i_ref_a_traj, i_ref_b_traj, i_ref_c_traj), (v_a_traj, v_b_traj, v_c_traj), t_sim, cost_func_val, omega_m_traj, T_e_traj, (i_d_traj, i_q_traj, i_q_cmd_traj) = results
    
    # Extract switching signals for each phase
    s_a = [s[0] for s in s_traj]
    s_b = [s[1] for s in s_traj]
    s_c = [s[2] for s in s_traj]
    # Plot results
    plot_results.plot_simulation_results(
        t_sim,
        i_a_traj, i_b_traj, i_c_traj,
        i_ref_a_traj, i_ref_b_traj, i_ref_c_traj,
        v_a_traj, v_b_traj, v_c_traj,
        s_a, s_b, s_c,
        omega_ref,
        omega_m_traj,
        T_e_traj,
        i_d_traj, i_q_traj, i_q_cmd_traj,
        cost_func_val,
        show_plots=show_plots
    )

    # --- PERFORMANCE REPORT GENERATION ---
    # Prepare essential data for performance report
    f_fund = 50.0  # fundamental frequency for harmonic analysis
    fs = 1 / sampling_rate
    max_harm = 20    # maximum harmonic order for analysis
    omega_m_traj = np.array(omega_m_traj)
    torque_traj = np.array(T_e_traj)
    vabc_traj = np.array([v_a_traj, v_b_traj, v_c_traj])
    iabc_traj = np.array([i_a_traj, i_b_traj, i_c_traj])
    P_nominal_motor = 4e3  # Example nominal power in Watts
    I_rated = P_nominal_motor / (math.sqrt(3) * V_rms_req)  # Rated current for TDD calculation
    # Generate performance report
    report_df, harmonic_data = perf_report.create_performance_report(
    t_sim,
    omega_ref,
    omega_m_traj,
    torque_traj,
    vabc_traj,
    iabc_traj,
    fs,
    f_fund,
    I_rated,
    max_harm,
    isc_il=100,
    simulation_name="Test Run #1"
    )

    perf_report.print_report(report_df)      # → prints clean summary to terminal
    perf_report.save_report_csv(report_df)   # → stores results to CSV

    return results
if __name__ == "__main__":
    simPowerConvControlSyst(show_plots=True)