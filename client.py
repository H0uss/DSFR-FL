import copy
import random
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics.pairwise import cosine_similarity

from augmentation_attacks import augment_gaussian_perturbation, augment_mixup, augment_smote
from models import train


class Client():
    def __init__(self, id ,trainloader, valloader, model, cfg, is_selfish, attack_method):
        self.id = id # client id


        self.trainloader = trainloader
        self.valloader = valloader
        self.num_added = []
        
        self.model = copy.deepcopy(model)
        self.base_model = copy.deepcopy(model)
        self.agg_weight = 0

        self.cfg = cfg

        self.is_selfish = is_selfish
        self.attack_method = attack_method
        self.active = 1
        self.sensitivity = []

        self.reward = 0

    def divide_data(self):
        # Flatten out all samples from the dataloader
        all_data = []
        all_labels = []

        for inputs, labels in self.trainloader:
            for i in range(inputs.size(0)):
                all_data.append(inputs[i])
                all_labels.append(labels[i])

        # Convert lists of tensors into single tensors
        all_data = torch.stack(all_data)
        all_labels = torch.stack(all_labels)

        # Random partition by number of samples, not by batch count
        num_parts = int(self.cfg.end_of_data_round / self.cfg.update_frequency)
        parts = random_partition(len(all_labels), num_parts)
        #parts = equal_partition(len(all_labels), num_parts)
        # Shuffle entire dataset before partitioning
        indices = torch.randperm(len(all_data))
        all_data = all_data[indices]
        all_labels = all_labels[indices]

        loaders = []
        start = 0
        for part_size in parts:
            end = start + part_size
            data_chunk = all_data[start:end]
            label_chunk = all_labels[start:end]

            dataset = TensorDataset(data_chunk, label_chunk)
            loader = DataLoader(dataset, batch_size=self.cfg.train_config['batch_size'], shuffle=False)
            loaders.append(loader)

            start = end

        self.loaders = loaders
        self.train_data = self.loaders[0]
        self.data_size = len(self.train_data.dataset)
        self.loaders = self.loaders[1:]
        self.baseline_data = self.loaders[0]


    
    def concatenate_loaders(self, loader1, loader2, shuffle=False):
        data_list = []
        label_list = []

        # Helper to extract all batches
        def extract(loader):
            for x, y in loader:
                data_list.append(x)
                label_list.append(y)

        extract(loader1)
        extract(loader2)

        # Concatenate all tensors along the batch dimension
        all_data = torch.cat(data_list, dim=0)
        all_labels = torch.cat(label_list, dim=0)

        # Create new DataLoader
        dataset = TensorDataset(all_data, all_labels)
        return DataLoader(dataset, batch_size=self.cfg.train_config['batch_size'] , shuffle=shuffle)
    
    def cosine_diverse_concat(self, loader1, loader2, shuffle=False, similarity_thresh=0.99):
        def flatten_loader(loader):
            data_list, label_list = [], []
            for x, y in loader:
                data_list.append(x)
                label_list.append(y)
            data = torch.cat(data_list, dim=0)
            labels = torch.cat(label_list, dim=0)
            return data, labels

        # Step 1: Flatten both datasets
        data1, labels1 = flatten_loader(loader1)
        data2, labels2 = flatten_loader(loader2)

        # Flatten to 2D: [N, D]
        data1_flat = data1.view(data1.size(0), -1).cpu().numpy()
        data2_flat = data2.view(data2.size(0), -1).cpu().numpy()

        # Step 2: Compute cosine similarity matrix
        cos_sim_matrix = cosine_similarity(data2_flat, data1_flat)  # shape: [len(data2), len(data1)]
        max_similarities = cos_sim_matrix.max(axis=1)

        # Step 3: Filter loader2 samples with low similarity to loader1
        keep_mask = max_similarities < similarity_thresh
        diverse_data2 = data2[keep_mask]
        diverse_labels2 = labels2[keep_mask]

        # Report how many were rejected
        num_total = len(data2)
        num_added = keep_mask.sum().item()
        num_rejected = num_total - num_added
        self.num_added.append(num_added)
        #print(f"{num_rejected} out of {num_total} samples from loader2 were too similar and not added.")

        # Step 4: Combine
        final_data = torch.cat([data1, diverse_data2], dim=0)
        final_labels = torch.cat([labels1, diverse_labels2], dim=0)

        dataset = TensorDataset(final_data, final_labels)
        return DataLoader(dataset, batch_size=self.cfg.train_config['batch_size'], shuffle=shuffle)
    
        
    def update_data(self):
        if self.is_selfish == 0:
            try:
                #self.train_data = self.concatenate_loaders(self.train_data, self.loaders[0])
                self.train_data = self.cosine_diverse_concat(self.train_data, self.loaders[0], similarity_thresh=95)
                self.data_size = len(self.train_data.dataset)
                #print(f"client {self.id} has now {self.data_size}")
                self.loaders = self.loaders[1:]
            except:
                pass
        else:
            if self.attack_method == "duplicate":
                self.train_data = self.cosine_diverse_concat(self.train_data, self.train_data) 
                self.data_size = len(self.train_data.dataset)
            elif self.attack_method == "gaussian":
                augmented_data = augment_gaussian_perturbation(self.baseline_data)
                self.train_data = self.concatenate_loaders(self.train_data, augmented_data)
                self.data_size = len(self.train_data.dataset)
            elif self.attack_method == "smote":
                augmented_data = augment_smote(self.baseline_data)
                self.train_data = self.concatenate_loaders(self.train_data, augmented_data)
                self.data_size = len(self.train_data.dataset)
            elif self.attack_method == "mixup":
                augmented_data = augment_mixup(self.baseline_data)
                self.train_data = self.concatenate_loaders(self.train_data, augmented_data)
                self.data_size = len(self.train_data.dataset)



    def fit(self, criterion, device):
        self.base_model = copy.deepcopy(self.model)
        optim = torch.optim.SGD(
            self.model.parameters(),
            lr=self.cfg.train_config['lr'],
            momentum=self.cfg.train_config['momentum'],
            weight_decay=self.cfg.train_config['weight_decay']
                                    )   
        epsilon = self.cfg.train_config['epsilon']
        end_time  = train(self.model, criterion ,self.train_data, self.valloader ,optim, epsilon ,self.cfg.num_epochs, device)
        
        self.delta = [new - old for new, old in zip(self.model.parameters(),self.base_model.parameters())]

        return end_time
    

    def set_parameters(self, model):
        self.model.load_state_dict(copy.deepcopy(model))

    def get_parameters(self):
        return self.model.state_dict()
    

def spawn_clients(trainloaders, valloaders ,model,cfg):
    id = 0
    clients = []
    selfish_ids = random.sample(range(len(trainloaders)), int(len(trainloaders) * cfg.selfish_ratio))
    for trainloader_, valloader_ in zip(trainloaders,valloaders):
        if id in selfish_ids:
            is_selfish = 1
        else:
            is_selfish = 0
        cc = Client(id ,trainloader_,valloader_, model ,cfg, is_selfish, cfg.attack_method)
        cc.divide_data()
        id+=1
        clients.append(cc)
    
    return clients, selfish_ids




def random_partition(total, N):
    """Return a list of N random positive integers summing to total."""
    if N <= 0:
        raise ValueError("N must be positive")
    if total < N:
        raise ValueError("Cannot divide 'total' into more than 'total' positive integers")
    
    # Generate N-1 sorted random integers between 1 and total-1 (cut points)
    cuts = sorted(random.sample(range(1, total), N - 1))
    
    # Include 0 and total as endpoints to compute differences
    parts = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, N - 1)] + [total - cuts[-1]]
    
    return parts

def equal_partition(total, N):
    """Return a list of N nearly equal positive integers summing to total."""
    if N <= 0:
        raise ValueError("N must be positive")
    if total < N:
        raise ValueError("Cannot divide 'total' into more than 'total' positive integers")

    base = total // N
    remainder = total % N

    # Distribute the remainder across the first `remainder` parts
    parts = [base + 1] * remainder + [base] * (N - remainder)

    return parts






