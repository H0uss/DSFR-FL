import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch
from torch.nn.functional import cosine_similarity
from models import evaluate_model



class Server():
    def __init__(self, cfg ,clients, model, testset ,device):
        self.clients = clients
        self.model = copy.deepcopy(model)
        self.testset = testset
        self.cfg = cfg
        self.device = device

        self.previous_global_model = copy.deepcopy(model)
        self.proxy_model = copy.deepcopy(model)

        self.updates = {}
        self.flagged = []
        self.global_models = []
        self.gradients_evolutions = {}
        self.norm = []

        for client in self.clients:
            self.updates[client.id] = []

        for client in self.clients:
            self.gradients_evolutions[client.id] = []


        self.h = {client.id: 0 for client in self.clients}           # No historical participation yet


    def launch_training(self, clients, criterion, fl_round):
        self.global_models.append(copy.deepcopy(self.model))
        self.previous_global_model = copy.deepcopy(self.model)
        
        # Update local dataset
        for client in self.clients:
            client.active = 0
            if fl_round % self.cfg.update_frequency == 0 and fl_round < self.cfg.end_of_data_round:
                client.update_data()

        # Selected clients 
        for client in clients:
            client.model.load_state_dict(self.model.state_dict())
            client.active = 1

        
        times = []
        local_models = []
        data_sizes = []
        deltas = []
        def train_client(client):
            t = client.fit(criterion, self.device)
            return t, client.model, client.data_size, client.id, client.delta

        with ThreadPoolExecutor() as executor:
            futures = {executor.submit(train_client, client): client for client in clients if client.active}

            for future in as_completed(futures):
                t, model, size, id, delta = future.result()
                times.append(t)
                local_models.append(model)
                data_sizes.append(size)
                deltas.append(delta)
                self.updates[id].append((model, size, delta))
        
        self.model.load_state_dict(weighted_aggregation(local_models, data_sizes, self.device))
        self.norm.append(model_diff_norm(self.global_models[-1], self.model, norm_type=2))  # L2 norm
        #print(f"L2 norm difference between models: {self.norm}")

    def investigate(self, start_idx, selfish_ids):
        for client_id, client in zip(self.updates.keys(), self.clients):
            if client.active:
                client_models , client_data_sizes, deltas = zip(*self.updates[client_id])
                
                gradients = extract_gradients(self.global_models[start_idx:], client_models[start_idx:], self.cfg.train_config['lr'])
                euc, cos = compute_similarity_metrics(gradients)
                self.gradients_evolutions[client_id].append(min(cos))

                sensitivity_window = [(1- c)/n for c,n in zip(cos, self.norm[start_idx:])]
                client.sensitivity.append(max(sensitivity_window))
    

    def g_model_converged(self, eps):
        if model_diff_norm(self.model, self.global_models[-1], norm_type=2) < eps:
            return True
        else:
            return False

    def evaluate(self, criterion):
        accuracy, precision, recall, f1, total_loss = evaluate_model(self.model, self.testset, self.device, "binary", criterion)
        print("\n TEST SET METRICS: Accuracy: ", accuracy, " Precision: ", precision, " Recall: ", recall, " F1 score: ", f1, ' Total Loss: ', total_loss)



def vectorize_models(models):
    return [torch.nn.utils.parameters_to_vector(m.parameters()).detach().cpu() for m in models]

def extract_gradients(global_models, client_models, eta):
    gradients = []
    for g_model, c_model in zip(global_models, client_models):
        global_params = torch.nn.utils.parameters_to_vector(g_model.parameters())
        client_params = torch.nn.utils.parameters_to_vector(c_model.parameters())
        grad = (global_params - client_params) / eta
        gradients.append(grad)
    return gradients


def gradient_similarity(gradients):
    similarities = [
        cosine_similarity(g_prev.unsqueeze(0), g_curr.unsqueeze(0)).item()
        for g_prev, g_curr in zip(gradients[:-1], gradients[1:])
    ]
    return similarities



def compute_similarity_metrics(gradients):
    """
    Compute euclidean distances, cosine similarities, and jitter between consecutive gradients.

    Parameters:
    - gradients: List of flattened torch.Tensor gradients or deltas per round

    Returns:
    - euclidean_distances: List of L2 distances between rounds
    - cosine_similarities: List of cosine similarities between rounds
    - jitter: Scalar float, average cosine drift between rounds (1 - cosine similarity)
    """
    euclidean_distances = [
        torch.norm(gradients[i] - gradients[i - 1]).item()
        for i in range(len(gradients) - 1, 0, -1)
    ]

    cosine_similarities = [
        cosine_similarity(gradients[i].unsqueeze(0), gradients[i - 1].unsqueeze(0)).item()
        for i in range(len(gradients) - 1, 0, -1)
    ]

    return euclidean_distances, cosine_similarities


def model_diff_norm(model1, model2, norm_type=2):
    diff = 0.0
    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        diff += torch.norm(p1.data - p2.data, p=norm_type).item() ** norm_type
    return diff ** (1.0 / norm_type)

def weighted_aggregation(w, agg_weights, device):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0].to(device).state_dict())
    total_agg_weights = torch.tensor(sum(agg_weights), device=device)
    for key in w_avg:
        w_avg[key] *= (torch.tensor(agg_weights[0], device=device)/total_agg_weights)
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i].to(device).state_dict()[key] * (torch.tensor(agg_weights[i], device=device)/total_agg_weights)
    return w_avg