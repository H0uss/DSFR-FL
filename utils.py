import statistics
from dtaidistance import dtw
import numpy as np
import random

def analyze_dataloaders(dataloaders):
    label_distribution_per_client = []
    variance_per_client = []
    num_samples_per_client = []
    j=0
    for dataloader in dataloaders:
        labels = []
        for _, batch_labels in dataloader:
        # Append the batch of labels to the list
            labels.extend(batch_labels.tolist())
        label_distribution_per_client.append(labels)
        variance_per_client.append(statistics.variance(labels))
        num_samples_per_client.append(len(labels))
        print("Label Category in Client " , j,':',set(labels))
        print("Variance of labels in Client ", j , ':', variance_per_client[j])
        print("Number of Samples in Client ", j , ':', num_samples_per_client[j])
        print("*********", flush=True)
        j+=1


def divide_list_randomly(lst, N):
    random.shuffle(lst)  # Shuffle the list in place
    return [lst[i::N] for i in range(N)]  # Distribute items round-robin style

def dtw_algo(clients, nu):
    miss_classified_clients = []
    detected_free_riders = []
    X = []
    for client in clients:
        X.append(client.sensitivity)
    # Compute distance matrix
    #distance_matrix = distance_matrix_fast(np.array(X))
    N = len(X)
    avg_distances = []
    for i in range(N):
        dist_sum = 0
        count = 0
        for j in range(N):
            if i != j:
                dist_sum += dtw.distance(X[i], X[j])
                count += 1
        avg_distances.append(dist_sum / count)

    # Print average distance of each sequence
    for client, d in zip(clients , avg_distances):
        print(f"Sequence {client.id}: avg DTW distance = {d:.4f} True label {client.is_selfish}")

    mu = np.mean(avg_distances)
    sigma = np.std(avg_distances)
    threshold = mu + nu * sigma  # or adjust as needed

    for client, d in zip(clients, avg_distances):
        label = "ABNORMAL" if d > threshold else "NORMAL"
        print(f"Sequence {client.id} → {label} True label {client.is_selfish}")
        if label == "ABNORMAL" and client.is_selfish == 1:
            detected_free_riders.append(client)
        elif label == "ABNORMAL" and client.is_selfish == 0:
            miss_classified_clients.append(client)
    return detected_free_riders, miss_classified_clients
        
def investigate_false_positives(clients):
    for client in clients:
        print(f"Number of samples added through the FL experiment FALSE POSITIVES {client.num_added}")

def investigate_all(clients):
    for client in clients:
        print(f"Number of samples added through the FL experiment {client.num_added}")


