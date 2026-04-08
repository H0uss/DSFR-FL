
from augmentation_attacks import augment_gaussian_perturbation, augment_mixup, augment_smote
from server import Server
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from client import spawn_clients
from cfg_parser import  get_dataset_and_model
from dataset import partition_and_prepare_dataset

from utils import analyze_dataloaders, dtw_algo, investigate_all, investigate_false_positives
import matplotlib.lines as mlines
import torch.multiprocessing as mp
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import contextlib
import os
@hydra.main(config_path="conf", config_name="base", version_base=None)
def main(cfg: DictConfig):

    global exp_name 
    update_frequency = cfg.update_frequency
    os.makedirs("./experiments/"+str(update_frequency), exist_ok=True)
    exp_name = "./experiments/" + str(update_frequency) + '/' + cfg.dataset + '_' + str(cfg.num_clients)  + '_' + str(cfg.selfish_ratio) + '_' + str(cfg.dir_alpha) + '_' + str(cfg.update_frequency) + '_' + str(cfg.investigation_frequency)   + str(os.getpid())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #num_gpus = torch.cuda.device_count()
    with open(f"{exp_name}.log", "w") as f:
        with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            print(f"Starting experiment: {exp_name}")
            ## 1. Parse config
            print(OmegaConf.to_yaml(cfg))

            ## 2. Prepare Model and Dataset
            init_model, trainset, testset, valset = get_dataset_and_model(cfg)
            print("Model Num Parameters " , sum(p.numel() for p in init_model.parameters() if p.requires_grad))
            ## 3. Partition the dataset
            trainloaders, validationloaders, testloader, global_valloader  = partition_and_prepare_dataset(trainset, 
                                                                                            testset ,
                                                                                            valset, 
                                                                                            cfg.num_clients,
                                                                                            cfg.train_config['batch_size'] ,
                                                                                            csv = True,
                                                                                            partition=cfg.partition_method, 
                                                                                            dir_alpha= cfg.dir_alpha,
                                                                                            major_classes_num = 0,
                                                                                            val_ratio=0.1) # parition = ["noniid-#label", "noniid-labeldir", "unbalance", "iid"]
            
            clients, selfish_ids = spawn_clients(trainloaders, validationloaders, init_model, cfg)
            criterion = torch.nn.BCEWithLogitsLoss()
            analyze_dataloaders(trainloaders)
            server = Server(cfg ,clients, init_model, testloader, device)
            print(f" Selfish clients Ids are {selfish_ids}")

            for round in range(cfg.num_rounds):
                ## 4. Local Training
                print(f'\n | Global Training Round : {round+1} |\n', flush=True)
                
                fl_round = round +1
                #candidates = server.sample_candidates()
                server.launch_training(server.clients, criterion, fl_round)
                server.evaluate(criterion)

                if fl_round % cfg.investigation_frequency == 0:
                    server.investigate(fl_round - cfg.investigation_frequency, selfish_ids)

                if server.g_model_converged(cfg.eps_global_model):
                    detected_free_riders, miss_classified_clients = dtw_algo(clients, cfg.nu)
                    break
                elif round == cfg.num_rounds -1:
                    detected_free_riders, miss_classified_clients = dtw_algo(clients, cfg.nu)
            investigate_false_positives(miss_classified_clients)
            investigate_all([client for client in clients if client not in miss_classified_clients])


        
        plt.figure(figsize=(12, 6))
        for client in clients:
            linestyle = '-' if not client.is_selfish else '--'
            plt.plot(client.sensitivity, linestyle=linestyle)

        
        plt.xlabel("Investigation Step", fontsize=16)
        plt.ylabel("Sensitivity", fontsize=16)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.tick_params(axis='both', which='major', labelsize=14)

        honest_line = mlines.Line2D([], [], color='black', linestyle='-', label='Honest')
        selfish_line = mlines.Line2D([], [], color='black', linestyle='--', label='Free-riders')

        plt.legend(handles=[honest_line, selfish_line], fontsize=14)

        plt.grid(True)
        plt.tight_layout()
        plt.savefig(exp_name + ".pdf", dpi=300, bbox_inches="tight")
        

        
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()