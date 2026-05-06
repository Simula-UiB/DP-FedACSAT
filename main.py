# With yaml parsing, here is the complete code for Expt_1/project_1/main.py:
import argparse
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import copy
import yaml
import json
import os
from datetime import datetime
from typing import Dict, Any, List


def set_global_seed(seed: int):
    """Seed Python, NumPy, and PyTorch for per-run reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ==========================================
# IMPORT YOUR PREVIOUSLY DEFINED FUNCTIONS
# ==========================================
from data_utils.calculate_baseline_q import calculate_baseline_q
from data_utils.calculate_exponential_q_curve import calculate_exponential_q_curve
from data_utils.get_data_loaders import get_data_loaders
from data_utils.get_model import get_model

from schedulers.scheduler_dp_fedavg_uniform import scheduler_dp_fedavg_uniform
from schedulers.scheduler_dp_fedavg_syg import scheduler_dp_fedavg_syg
from schedulers.scheduler_dp_fedavg_acs import scheduler_dp_fedavg_acs
from schedulers.setup_dp_fedavg_m import setup_dp_fedavg_m

from trainers.run_fedavg import run_fedavg
from trainers.run_training_with_schedule import run_training_with_schedule
from trainers.run_dp_fedavg_m import run_dp_fedavg_m
from trainers.run_dpfedsam_with_schedule import run_dpfedsam_with_schedule
from trainers.run_acs_dpfedsat_with_schedule import run_acs_dpfedsat_with_schedule

# ==========================================
# UTILS: CONFIG & SAVING
# ==========================================
class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for numpy types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def load_config(path: str) -> Dict[str, Any]:
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def save_results(dataset_name: str, results: Dict[str, Any], output_dir: str = "results"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/{dataset_name}_{timestamp}.json"
    
    with open(filename, 'w') as f:
        json.dump(results, f, cls=NumpyEncoder, indent=4)
    print(f"Results saved to {filename}")

# ==========================================
# VISUALIZATION UTILS
# ==========================================
def plot_comparison(
    dataset_name: str, 
    results: Dict[str, Any], 
    total_rounds: int,
    output_dir: str = "plots"
):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    rounds = np.arange(1, total_rounds + 1)
    
    fig, axs = plt.subplots(2, 3, figsize=(20, 10))
    fig.suptitle(f"DP-FL Method Comparison on {dataset_name.upper()}", fontsize=16)
    
    styles = {
        'FedAvg': {'c': 'black', 'ls': '--'},
        'DP-FedAvg': {'c': 'gray', 'ls': '-'},
        'SYG': {'c': 'blue', 'ls': '-'},
        'DP-FedAvg-M': {'c': 'orange', 'ls': '-'},
        'ACS': {'c': 'red', 'ls': '-'},
        'DP-FedSAM': {'c': 'purple', 'ls': '-'},
        'ACS-DP-FedSAT': {'c': 'green', 'ls': '-'}
    }

    # Helper to get style safely
    def get_style(name):
        return styles.get(name, {'c': 'green', 'ls': '-'})

    def _plot_with_band(ax, name, mean_key, std_key, res, style):
        mean = np.asarray(res[mean_key], dtype=float)
        ax.plot(rounds, mean, label=name, color=style['c'], linestyle=style['ls'])
        if std_key in res and res[std_key] is not None:
            std = np.asarray(res[std_key], dtype=float)
            ax.fill_between(rounds, mean - std, mean + std,
                            color=style['c'], alpha=0.15, linewidth=0)

    # --- ROW 1: PERFORMANCE ---
    # 1. Test Accuracy
    ax = axs[0, 0]
    for name, res in results.items():
        if 'acc' in res:
            _plot_with_band(ax, name, 'acc', 'acc_std', res, get_style(name))
    ax.set_title("Test Accuracy")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Training Loss
    ax = axs[0, 1]
    for name, res in results.items():
        if 'loss' in res:
            _plot_with_band(ax, name, 'loss', 'loss_std', res, get_style(name))
    ax.set_title("Training Loss")
    ax.grid(True, alpha=0.3)

    # 3. Privacy Budget Spent
    ax = axs[0, 2]
    for name, res in results.items():
        if 'eps_spent' in res and np.asarray(res['eps_spent']).any():
        # if 'eps_spent' in res and res['eps_spent']:
            s = get_style(name)
            ax.plot(rounds, res['eps_spent'], label=name, color=s['c'], linestyle=s['ls'])
    ax.set_title("Privacy Budget Consumed")
    ax.set_ylabel("Epsilon")
    ax.grid(True, alpha=0.3)

    # --- ROW 2: MECHANISM INTERNALS ---
    # 4. Sampling Rate q(t)
    ax = axs[1, 0]
    for name, res in results.items():
        if 'q_schedule' in res:
            data = res['q_schedule']
            if np.isscalar(data) or len(np.array(data).shape)==0: data = [data] * total_rounds
            s = get_style(name)
            ax.plot(rounds, data, label=name, color=s['c'], linestyle=s['ls'])
    ax.set_title("Sampling Rate q(t)")
    ax.grid(True, alpha=0.3)

    # 5. Noise Multiplier sigma(t)
    ax = axs[1, 1]
    for name, res in results.items():
        if 'sigma_schedule' in res:
            data = res['sigma_schedule']
            if np.isscalar(data) or len(np.array(data).shape)==0: data = [data] * total_rounds
            s = get_style(name)
            ax.plot(rounds, data, label=name, color=s['c'], linestyle=s['ls'])
    ax.set_title("Noise Multiplier σ(t)")
    ax.grid(True, alpha=0.3)

    # 6. Clipping Norm C(t)
    ax = axs[1, 2]
    for name, res in results.items():
        if 'clip_schedule' in res:
            data = res['clip_schedule']
            if isinstance(data, (float, int)): data = [data] * total_rounds
            s = get_style(name)
            ax.plot(rounds, data, label=name, color=s['c'], linestyle=s['ls'])
    ax.set_title("Clipping Norm C(t)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, f"{dataset_name}_{timestamp}.png")
    plt.savefig(plot_path)
    print(f"Plot saved to {plot_path}")
    # plt.show() # Uncomment if running in a notebook/environment with display


# ==========================================
# EXPERIMENT RUNNER
# ==========================================
def run_single_experiment(method: str, dataset_name: str, config: Dict, device: str,
                          seed: int = 42, partition: str = 'iid', dirichlet_alpha: float = 0.5):
    """
    Dispatches based on method name, using config dictionary for parameters.
    """
    print(f"\n{'='*60}\nRunning {method} on {dataset_name}\n{'='*60}")
    
    # Unpack common config sections for readability
    exp_cfg = config['experiment']
    train_cfg = config['training']
    priv_cfg = config['privacy']
    samp_cfg = config['sampling']
    meth_cfg = config['methods']
    
    num_clients = exp_cfg['num_clients']
    total_rounds = exp_cfg['total_rounds']
    
    metrics = {}
    
    # ----------------------------------------------------
    # BASELINE 1: FedAvg
    # ----------------------------------------------------
    if method == "FedAvg":
        acc, loss = run_fedavg(
            dataset_name=dataset_name,
            num_clients=num_clients,
            total_rounds=total_rounds,
            lr=train_cfg['lr'],
            batch_size=train_cfg['batch_size'],
            # We use baseline_uniform params for FedAvg 'phases' if needed, or defaults
            saving_rounds=meth_cfg['baseline_uniform']['saving_rounds'],
            spending_rounds=meth_cfg['baseline_uniform']['spending_rounds'],
            q_min=samp_cfg['min_sampling'],
            q_max=samp_cfg['max_sampling'],
            device=device,
            seed=seed,
            partition=partition,
            dirichlet_alpha=dirichlet_alpha,
            local_epochs=train_cfg.get('local_epochs', 1),
        )
        metrics = {'acc': acc, 'loss': loss}

    # ----------------------------------------------------
    # BASELINE 2: DP-FedAvg (Uniform)
    # ----------------------------------------------------
    elif method == "DP-FedAvg":
        schedule = scheduler_dp_fedavg_uniform(
            num_clients=num_clients,
            total_rounds=total_rounds,
            max_epsilon=priv_cfg['max_epsilon'],
            clip_norm=priv_cfg['initial_clip_norm'],
            delta=priv_cfg['delta'],
            saving_rounds=meth_cfg['baseline_uniform']['saving_rounds'],
            spending_rounds=meth_cfg['baseline_uniform']['spending_rounds'],
            q_min=samp_cfg['min_sampling'],
            q_max=samp_cfg['max_sampling']
        )
        
        packed_schedule = {'schedule': []}
        for t in range(total_rounds):
            packed_schedule['schedule'].append({
                'q_n': [schedule['q_n'][t]] * num_clients,
                'sigma_n': [schedule['sigma_n'][t]] * num_clients,
                'c_n': [schedule['c_n'][t]] * num_clients,
                'global_q': schedule['global_q'],
                'global_sigma': schedule['global_sigma'],
                'eps_spent_avg': schedule['eps_spent'][t]
            })

        acc, loss = run_training_with_schedule(
            schedule_data=packed_schedule,
            dataset_name=dataset_name,
            num_clients=num_clients,
            total_rounds=total_rounds,
            lr=train_cfg['lr'],
            batch_size=train_cfg['batch_size'],
            device=device,
            seed=seed,
            partition=partition,
            dirichlet_alpha=dirichlet_alpha,
            local_epochs=train_cfg.get('local_epochs', 1),
        )
        metrics = {
            'acc': acc, 'loss': loss,
            'q_schedule': schedule['q_n'], 
            'sigma_schedule': schedule['sigma_n'],
            'clip_schedule': schedule['c_n'],
            'eps_spent': schedule['eps_spent']
        }

    # ----------------------------------------------------
    # BASELINE 3: SYG
    # ----------------------------------------------------
    elif method == "SYG":
        schedule = scheduler_dp_fedavg_syg(
            num_clients=num_clients,
            total_rounds=total_rounds,
            max_epsilon=priv_cfg['max_epsilon'],
            clip_norm=priv_cfg['initial_clip_norm'],
            delta=priv_cfg['delta'],
            q_min=samp_cfg['min_sampling'],
            q_max=samp_cfg['max_sampling'],
            transition_round=meth_cfg['syg']['transition_round']
        )
        
        packed_schedule = {'schedule': []}
        for t in range(total_rounds):
            packed_schedule['schedule'].append({
                'q_n': [schedule['q_n'][t]] * num_clients,
                'sigma_n': [schedule['sigma_n'][t]] * num_clients,
                'c_n': [schedule['c_n'][t]] * num_clients,
                'global_q': schedule['q_n'][t],
                'global_sigma': schedule['sigma_n'][t],
                'eps_spent_avg': schedule['eps_spent'][t]
            })

        acc, loss = run_training_with_schedule(
            schedule_data=packed_schedule,
            dataset_name=dataset_name,
            num_clients=num_clients,
            total_rounds=total_rounds,
            lr=train_cfg['lr'],
            batch_size=train_cfg['batch_size'],
            device=device,
            seed=seed,
            partition=partition,
            dirichlet_alpha=dirichlet_alpha,
            local_epochs=train_cfg.get('local_epochs', 1),
        )
        metrics = {
            'acc': acc, 'loss': loss,
            'q_schedule': schedule['q_n'], 
            'sigma_schedule': schedule['sigma_n'],
            'clip_schedule': schedule['c_n'],
            'eps_spent': schedule['eps_spent']
        }

    # ----------------------------------------------------
    # BASELINE 4: DP-FedAvg-M
    # ----------------------------------------------------
    elif method == "DP-FedAvg-M":
        dp_params = setup_dp_fedavg_m(
            num_clients=num_clients,
            total_rounds=total_rounds,
            max_epsilon=priv_cfg['max_epsilon'],
            delta=priv_cfg['delta'],
            saving_rounds=meth_cfg['baseline_uniform']['saving_rounds'],
            spending_rounds=meth_cfg['baseline_uniform']['spending_rounds'],
            q_min=samp_cfg['min_sampling'],
            q_max=samp_cfg['max_sampling'],
            quantile_budget_share=meth_cfg['dp_fedavg_m']['quantile_share']
        )
        
        acc, loss, clip_trace = run_dp_fedavg_m(
            dp_params=dp_params,
            dataset_name=dataset_name,
            num_clients=num_clients,
            total_rounds=total_rounds,
            lr=train_cfg['lr'],
            batch_size=train_cfg['batch_size'],
            initial_clip_norm=priv_cfg['initial_clip_norm'],
            learning_rate_c=meth_cfg['dp_fedavg_m']['learning_rate_c'],
            target_quantile=meth_cfg['dp_fedavg_m']['target_quantile'],
            device=device,
            seed=seed,
            partition=partition,
            dirichlet_alpha=dirichlet_alpha,
            local_epochs=train_cfg.get('local_epochs', 1),
        )
        
        # Estimate epsilon spend (Linear for M approx)
        eps_linear = np.linspace(0, priv_cfg['max_epsilon'], total_rounds)
        
        metrics = {
            'acc': acc, 'loss': loss,
            'q_schedule': dp_params['q_n'],
            'sigma_schedule': dp_params['sigma_model_n'],
            'clip_schedule': clip_trace,
            'eps_spent': eps_linear
        }

    # ----------------------------------------------------
    # PROPOSED: ACS
    # ----------------------------------------------------
    elif method == "ACS":
        schedule = scheduler_dp_fedavg_acs(
            num_clients=num_clients,
            total_rounds=total_rounds,
            max_epsilon=priv_cfg['max_epsilon'],
            clip_norm=priv_cfg['initial_clip_norm'],
            delta=priv_cfg['delta'],
            q_min=samp_cfg['min_sampling'],
            q_max=samp_cfg['max_sampling'],
            gamma=meth_cfg['acs']['gamma']
        )
        
        packed_schedule = {'schedule': []}
        for t in range(total_rounds):
            packed_schedule['schedule'].append({
                'q_n': [schedule['q_n'][t]] * num_clients,
                'sigma_n': [schedule['sigma_n'][t]] * num_clients,
                'c_n': [schedule['c_n'][t]] * num_clients,
                'global_q': schedule['q_n'][t],
                'global_sigma': schedule['sigma_n'][t],
                'eps_spent_avg': schedule['eps_spent'][t]
            })

        acc, loss = run_training_with_schedule(
            schedule_data=packed_schedule,
            dataset_name=dataset_name,
            num_clients=num_clients,
            total_rounds=total_rounds,
            lr=train_cfg['lr'],
            batch_size=train_cfg['batch_size'],
            device=device,
            seed=seed,
            partition=partition,
            dirichlet_alpha=dirichlet_alpha,
            local_epochs=train_cfg.get('local_epochs', 1),
        )
        metrics = {
            'acc': acc, 'loss': loss,
            'q_schedule': schedule['q_n'], 
            'sigma_schedule': schedule['sigma_n'],
            'clip_schedule': schedule['c_n'],
            'eps_spent': schedule['eps_spent']
        }

    # ----------------------------------------------------
    # NEW METHOD 1: DP-FedSAM (Shi et al., CVPR 2023)
    # Uses SAM optimizer locally (2x backprop) with uniform DP schedule.
    # Under client-level DP, privacy cost is same as DP-FedAvg.
    # ----------------------------------------------------
    elif method == "DP-FedSAM":
        # Use the uniform scheduler (same privacy schedule as DP-FedAvg)
        schedule = scheduler_dp_fedavg_uniform(
            num_clients=num_clients,
            total_rounds=total_rounds,
            max_epsilon=priv_cfg['max_epsilon'],
            clip_norm=priv_cfg['initial_clip_norm'],
            delta=priv_cfg['delta'],
            saving_rounds=meth_cfg['baseline_uniform']['saving_rounds'],
            spending_rounds=meth_cfg['baseline_uniform']['spending_rounds'],
            q_min=samp_cfg['min_sampling'],
            q_max=samp_cfg['max_sampling']
        )
        
        packed_schedule = {'schedule': []}
        for t in range(total_rounds):
            packed_schedule['schedule'].append({
                'q_n': [schedule['q_n'][t]] * num_clients,
                'sigma_n': [schedule['sigma_n'][t]] * num_clients,
                'c_n': [schedule['c_n'][t]] * num_clients,
                'global_q': schedule['q_n'][t],
                'global_sigma': schedule['sigma_n'][t],
                'eps_spent_avg': schedule['eps_spent'][t]
            })

        # Get SAM hyperparameter rho from config (default 0.05)
        sam_rho = meth_cfg.get('dp_fedsam', {}).get('rho', 0.05)

        acc, loss = run_dpfedsam_with_schedule(
            schedule_data=packed_schedule,
            dataset_name=dataset_name,
            num_clients=num_clients,
            total_rounds=total_rounds,
            lr=train_cfg['lr'],
            batch_size=train_cfg['batch_size'],
            rho=sam_rho,
            device=device,
            seed=seed,
            partition=partition,
            dirichlet_alpha=dirichlet_alpha,
            local_epochs=train_cfg.get('local_epochs', 1),
        )
        metrics = {
            'acc': acc, 'loss': loss,
            'q_schedule': schedule['q_n'], 
            'sigma_schedule': schedule['sigma_n'],
            'clip_schedule': schedule['c_n'],
            'eps_spent': schedule['eps_spent']
        }

    # ----------------------------------------------------
    # NEW METHOD 2: ACS-DP-FedSAT
    # DP-SAT gradient reuse (1x backprop) + Exponential ACS scheduling.
    # Combines compute efficiency with time-adaptive privacy spending.
    # ----------------------------------------------------
    elif method == "ACS-DP-FedSAT":
        # Use the ACS exponential scheduler (same as ACS method)
        schedule = scheduler_dp_fedavg_acs(
            num_clients=num_clients,
            total_rounds=total_rounds,
            max_epsilon=priv_cfg['max_epsilon'],
            clip_norm=priv_cfg['initial_clip_norm'],
            delta=priv_cfg['delta'],
            q_min=samp_cfg['min_sampling'],
            q_max=samp_cfg['max_sampling'],
            gamma=meth_cfg.get('acs_dp_fedsat', {}).get('gamma', 
                  meth_cfg['acs']['gamma'])  # Reuse ACS gamma by default
        )
        
        packed_schedule = {'schedule': []}
        for t in range(total_rounds):
            packed_schedule['schedule'].append({
                'q_n': [schedule['q_n'][t]] * num_clients,
                'sigma_n': [schedule['sigma_n'][t]] * num_clients,
                'c_n': [schedule['c_n'][t]] * num_clients,
                'global_q': schedule['q_n'][t],
                'global_sigma': schedule['sigma_n'][t],
                'eps_spent_avg': schedule['eps_spent'][t]
            })

        # Get SAT rho from config (default 0.05)
        sat_rho = meth_cfg.get('acs_dp_fedsat', {}).get('rho', 0.05)

        acc, loss = run_acs_dpfedsat_with_schedule(
            schedule_data=packed_schedule,
            dataset_name=dataset_name,
            num_clients=num_clients,
            total_rounds=total_rounds,
            lr=train_cfg['lr'],
            batch_size=train_cfg['batch_size'],
            rho=sat_rho,
            device=device,
            seed=seed,
            partition=partition,
            dirichlet_alpha=dirichlet_alpha,
            local_epochs=train_cfg.get('local_epochs', 1),
        )
        metrics = {
            'acc': acc, 'loss': loss,
            'q_schedule': schedule['q_n'], 
            'sigma_schedule': schedule['sigma_n'],
            'clip_schedule': schedule['c_n'],
            'eps_spent': schedule['eps_spent']
        }

    return metrics

# ==========================================
# MULTI-SEED AGGREGATION
# ==========================================
def _aggregate_seed_runs(per_seed_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Given a list of metrics dicts (one per seed) for the same method, return
    a single dict where every per-round numeric series is replaced by its
    across-seed mean and a sibling `<key>_std` array. Non-series values
    (scalars, schedules that don't depend on the seed) are taken from the
    first run.
    """
    if not per_seed_metrics:
        return {}
    if len(per_seed_metrics) == 1:
        return per_seed_metrics[0]

    agg: Dict[str, Any] = {}
    keys = per_seed_metrics[0].keys()
    # Series we want mean/std for across seeds.
    series_keys = {'acc', 'loss'}
    for k in keys:
        values = [m.get(k) for m in per_seed_metrics if k in m]
        if k in series_keys:
            try:
                stacked = np.stack([np.asarray(v, dtype=float) for v in values], axis=0)
                agg[k] = stacked.mean(axis=0).tolist()
                agg[f"{k}_std"] = stacked.std(axis=0, ddof=0).tolist()
            except Exception:
                agg[k] = values[0]
        else:
            # Schedules / scalars: keep the first run's value (deterministic
            # given config; doesn't depend on the training seed).
            agg[k] = values[0]
    # Also report a final-round summary for convenience.
    if 'acc' in agg:
        agg['final_acc_mean'] = float(np.asarray(agg['acc'])[-1])
        agg['final_acc_std'] = float(np.asarray(agg.get('acc_std', [0.0]))[-1])
    return agg


def run_multi_seed_experiment(
    method: str,
    dataset_name: str,
    config: Dict,
    device: str,
    seeds: List[int],
    partition: str,
    dirichlet_alpha: float,
) -> Dict[str, Any]:
    """Run `method` once per seed and aggregate the results."""
    per_seed: List[Dict[str, Any]] = []
    for seed in seeds:
        print(f"\n--- {method} on {dataset_name} | seed={seed} ---")
        set_global_seed(seed)
        metrics = run_single_experiment(
            method, dataset_name, config, device,
            seed=seed, partition=partition, dirichlet_alpha=dirichlet_alpha,
        )
        per_seed.append(metrics)

    aggregated = _aggregate_seed_runs(per_seed)
    aggregated['_seeds'] = list(seeds)
    aggregated['_per_seed_acc'] = [m.get('acc') for m in per_seed]
    aggregated['_per_seed_loss'] = [m.get('loss') for m in per_seed]
    if 'final_acc_mean' in aggregated:
        print(f"[{method}] final accuracy across {len(seeds)} seed(s): "
              f"{aggregated['final_acc_mean']:.2f} ± {aggregated['final_acc_std']:.2f}")
    return aggregated


# ==========================================
# MAIN
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Run DP-FL Experiments")

    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config")
    parser.add_argument("--datasets", nargs='+', default=["mnist"],
                        help="Datasets to run (e.g., mnist cifar10)")
    parser.add_argument("--methods", nargs='+',
                        default=["FedAvg", "DP-FedAvg", "SYG", "DP-FedAvg-M", "ACS",
                                 "DP-FedSAM", "ACS-DP-FedSAT"],
                        help="Methods to run")
    parser.add_argument("--seeds", nargs='+', type=int, default=None,
                        help="One or more random seeds. Each method is run once per "
                             "seed and results are reported as mean ± std. "
                             "Overrides experiment.seeds in the YAML config.")
    parser.add_argument("--partition", type=str, choices=["iid", "noniid"], default=None,
                        help="Client data partition scheme. Overrides data.partition in YAML.")
    parser.add_argument("--dirichlet-alpha", type=float, default=None,
                        help="Dirichlet concentration alpha for non-IID partitioning. "
                             "Smaller => more heterogeneous. Overrides data.dirichlet_alpha.")
    parser.add_argument("--max-epsilon", type=float, default=None,
                        help="Maximum privacy budget epsilon. "
                             "Overrides privacy.max_epsilon in YAML.")
    

    parser.add_argument("--rho", type=float, default=None,
                        help="SAM/SAT perturbation radius. "
                             "Overrides methods.dp_fedsam.rho and methods.acs_dp_fedsat.rho.")
    parser.add_argument("--gamma", type=float, default=None,
                        help="ACS temperature parameter. "
                             "Overrides methods.acs.gamma and methods.acs_dp_fedsat.gamma.")
    parser.add_argument("--clip-norm", type=float, default=None,
                        help="Initial clipping threshold. "
                             "Overrides privacy.initial_clip_norm.")
    parser.add_argument("--num-clients", type=int, default=None,
                        help="Number of clients. "
                             "Overrides experiment.num_clients.")
    parser.add_argument("--local-epochs", type=int, default=None,
                        help="Number of local SGD epochs per client per round. "
                             "Overrides training.local_epochs.")
    # parser.add_argument("--rounds", type=int, default=,)

    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, args.config)
    if not os.path.exists(config_path):
        print(f"Current Working Directory: {os.getcwd()}")
        print(f"Script Directory: {script_dir}")
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    config = load_config(config_path)

    # Setup Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if config['experiment'].get('device'):
        device = config['experiment']['device'] if torch.cuda.is_available() else "cpu"

    # Resolve seeds (CLI overrides YAML; default to a single seed of 42)
    seeds = args.seeds if args.seeds is not None \
        else config['experiment'].get('seeds', [42])
    if isinstance(seeds, int):
        seeds = [seeds]

    # Resolve partition options (CLI overrides YAML)
    data_cfg = config.get('data', {}) or {}
    partition = args.partition if args.partition is not None \
        else data_cfg.get('partition', 'iid')
    dirichlet_alpha = args.dirichlet_alpha if args.dirichlet_alpha is not None \
        else float(data_cfg.get('dirichlet_alpha', 0.5))
    
    # Resolve max_epsilon (CLI overrides YAML)
    if args.max_epsilon is not None:
        config['privacy']['max_epsilon'] = args.max_epsilon

    # Resolve rho (applies to both DP-FedSAM and ACS-DP-FedSAT)
    if args.rho is not None:
        config['methods']['dp_fedsam']['rho'] = args.rho
        config['methods']['acs_dp_fedsat']['rho'] = args.rho

    # Resolve gamma (applies to both ACS and ACS-DP-FedSAT)
    if args.gamma is not None:
        config['methods']['acs']['gamma'] = args.gamma
        config['methods']['acs_dp_fedsat']['gamma'] = args.gamma

    # Resolve clip norm
    if args.clip_norm is not None:
        config['privacy']['initial_clip_norm'] = args.clip_norm

    # Resolve num_clients
    if args.num_clients is not None:
        config['experiment']['num_clients'] = args.num_clients

    # Resolve local_epochs
    if args.local_epochs is not None:
        config['training']['local_epochs'] = args.local_epochs

    print(f"Loaded config from {config_path}")
    print(f"Target Device: {device}")
    print(f"Seeds: {seeds}")
    print(f"Partition: {partition}"
          + (f" (Dirichlet alpha={dirichlet_alpha})" if partition != 'iid' else ""))

    for dataset in args.datasets:
        print(f"\n\n{'#'*80}")
        print(f"STARTING EXPERIMENTS FOR DATASET: {dataset.upper()}")
        print(f"{'#'*80}")

        dataset_results = {}

        for method in args.methods:
            try:
                metrics = run_multi_seed_experiment(
                    method, dataset, config, device,
                    seeds=seeds,
                    partition=partition,
                    dirichlet_alpha=dirichlet_alpha,
                )
                dataset_results[method] = metrics
            except Exception as e:
                print(f"Error running {method} on {dataset}: {e}")
                import traceback
                traceback.print_exc()

        # Stash run config alongside results so the JSON is self-describing.
        dataset_results['_run_config'] = {
            'seeds': list(seeds),
            'partition': partition,
            'dirichlet_alpha': dirichlet_alpha,
            'max_epsilon': config['privacy']['max_epsilon'],
            'initial_clip_norm': config['privacy']['initial_clip_norm'],
            'num_clients': config['experiment']['num_clients'],
            'total_rounds': config['experiment']['total_rounds'],
            'local_epochs': config['training'].get('local_epochs', 1),
            'rho_fedsam': config['methods']['dp_fedsam']['rho'],
            'rho_fedsat': config['methods']['acs_dp_fedsat']['rho'],
            'gamma_acs': config['methods']['acs']['gamma'],
            'gamma_fedsat': config['methods']['acs_dp_fedsat']['gamma'],
        }

        save_results(dataset, dataset_results, output_dir=os.path.join(script_dir, "results"))

        # Plotting expects only method entries, drop the meta key.
        plot_results = {k: v for k, v in dataset_results.items() if not k.startswith('_')}
        plot_comparison(dataset, plot_results, config['experiment']['total_rounds'],
                        output_dir=os.path.join(script_dir, "plots"))
        print(f"Finished {dataset}.")

if __name__ == "__main__":
    main()


