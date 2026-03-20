import os
import yaml
from itertools import product

# Define base config
base_config = {
    'dataset': 'iomt_flow',
    'num_rounds': 30,
    'end_of_data_round': 30,
    'update_frequency': 2,
    'investigation_frequency': 3,
    'partition_method': 'noniid-labeldir',
    'dir_alpha': 1,
    'train_config': {
        'batch_size': 24,
        'epsilon': 0.01,
        'lr': 0.001,
        'momentum': 0,
        'weight_decay': 0.0005
    },
    'num_clients': 100,
    'selfish_ratio': 0.1,
    'eps_global_model': 0.001,
    'nu': 1,
    'rho': 10,
    'beta': 3,
    'lambda_': 0.2,
    'gamma': 2,
    'kappa': 1500,
    'alpha1': 1,
    'alpha2': 1,
    'num_candidates': 0.3,
    'num_participants': 0.1
}

# Define sweep parameters
num_clients_list = [50, 100, 200]
selfish_ratio_list = [0, 0.1, 0.2]

# Create output directory
output_dir = 'conf'
os.makedirs(output_dir, exist_ok=True)

# Generate all combinations and save YAMLs
for num_clients, selfish_ratio in product(num_clients_list, selfish_ratio_list):
    config = base_config.copy()
    config['num_clients'] = num_clients
    config['selfish_ratio'] = selfish_ratio

    filename = f"exp_clients_{num_clients}_selfish_{selfish_ratio}.yaml"
    filepath = os.path.join(output_dir, filename)

    # Save YAML
    with open(filepath, 'w') as f:
        yaml.dump(config, f, sort_keys=False)

    print(f"Saved config: {filepath}")
