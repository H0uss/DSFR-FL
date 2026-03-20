import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import random_split, DataLoader
from torch.utils.data import Subset, TensorDataset

from fedlab.utils.dataset.partition import VisionPartitioner, BasicPartitioner




def get_all_labels(dataset):
    all_labels = []

    # Iterate over the dataset to collect labels
    for _, labels in dataset:
        all_labels.append(labels)

    # Convert the list of labels to a single tensor
    all_labels_tensor = torch.stack(all_labels)

    return all_labels_tensor

def get_unsw_nb15(data_path: str = "./data"):
    
    train = pd.read_csv(data_path + '/unsw_train.csv')
    test = pd.read_csv(data_path + '/unsw_test.csv')

    train , global_val = train_test_split(train, test_size= 0.1, random_state= 42)

    val_target = torch.tensor(global_val['targets'].values.astype(np.float32))
    global_val = torch.tensor(global_val.drop('targets', axis = 1).values.astype(np.float32))
    val_tensor = TensorDataset(global_val, val_target)

    train_target = torch.tensor(train['targets'].values.astype(np.float32))
    train = torch.tensor(train.drop('targets', axis = 1).values.astype(np.float32))
    train_tensor = TensorDataset(train, train_target)

    test_target = torch.tensor(test['targets'].values.astype(np.float32))
    test = torch.tensor(test.drop('targets', axis = 1).values.astype(np.float32))
    test_tensor = TensorDataset(test, test_target)

    return train_tensor , test_tensor, val_tensor

def get_cicids(data_path: str = "./data"):
    
    train = pd.read_csv(data_path + '/cicids_train_binary.csv')
    test = pd.read_csv(data_path + '/cicids_test_binary.csv')

    train , global_val = train_test_split(train, test_size= 0.1, random_state= 42)

    val_target = torch.tensor(global_val['targets'].values.astype(np.float32))
    global_val = torch.tensor(global_val.drop('targets', axis = 1).values.astype(np.float32))
    val_tensor = TensorDataset(global_val, val_target)

    train_target = torch.tensor(train['Label'].values.astype(np.float32))
    train = torch.tensor(train.drop('Label', axis = 1).values.astype(np.float32))
    train_tensor = TensorDataset(train, train_target)

    test_target = torch.tensor(test['Label'].values.astype(np.float32))
    test = torch.tensor(test.drop('Label', axis = 1).values.astype(np.float32))
    test_tensor = TensorDataset(test, test_target)

    return train_tensor , test_tensor, val_tensor

def get_ciciot(data_path: str = "./data"):
    
    train = pd.read_csv(data_path + '/ciciot_train_data_binary.csv', engine="pyarrow")
    test = pd.read_csv(data_path + '/ciciot_test_data_binary.csv', engine="pyarrow")

    train , global_val = train_test_split(train, test_size= 0.1, random_state= 42)

    val_target = torch.tensor(global_val['targets'].values.astype(np.float32))
    global_val = torch.tensor(global_val.drop('targets', axis = 1).values.astype(np.float32))
    val_tensor = TensorDataset(global_val, val_target)

    train_target = torch.tensor(train['label'].values.astype(np.float32))
    train = torch.tensor(train.drop('label', axis = 1).values.astype(np.float32))
    train_tensor = TensorDataset(train, train_target)

    test_target = torch.tensor(test['label'].values.astype(np.float32))
    test = torch.tensor(test.drop('label', axis = 1).values.astype(np.float32))
    test_tensor = TensorDataset(test, test_target)

    return train_tensor , test_tensor, val_tensor

def get_ciciomt(data_path: str = "./data"):
    
    train = pd.read_csv(data_path + '/ciciomt_train_data_binary.csv', engine="pyarrow")
    test = pd.read_csv(data_path + '/ciciomt_test_data_binary.csv', engine="pyarrow")

    train , global_val = train_test_split(train, test_size= 0.1, random_state= 42)

    val_target = torch.tensor(global_val['label'].values.astype(np.float32))
    global_val = torch.tensor(global_val.drop('label', axis = 1).values.astype(np.float32))
    val_tensor = TensorDataset(global_val, val_target)

    train_target = torch.tensor(train['label'].values.astype(np.float32))
    train = torch.tensor(train.drop('label', axis = 1).values.astype(np.float32))
    train_tensor = TensorDataset(train, train_target)

    test_target = torch.tensor(test['label'].values.astype(np.float32))
    test = torch.tensor(test.drop('label', axis = 1).values.astype(np.float32))
    test_tensor = TensorDataset(test, test_target)

    return train_tensor , test_tensor, val_tensor

def get_N_biot(data_path: str = "./data"):
    
    train = pd.read_csv(data_path + '/train_data_binary_nbaiot.csv', engine="pyarrow")
    test = pd.read_csv(data_path + '/test_data_binary_nbaiot.csv', engine="pyarrow")

    train , global_val = train_test_split(train, test_size= 0.1, random_state= 42)

    val_target = torch.tensor(global_val['Attack_type'].values.astype(np.float32))
    global_val = torch.tensor(global_val.drop('Attack_type', axis = 1).values.astype(np.float32))
    val_tensor = TensorDataset(global_val, val_target)

    train_target = torch.tensor(train['Attack_type'].values.astype(np.float32))
    train = torch.tensor(train.drop('Attack_type', axis = 1).values.astype(np.float32))
    train_tensor = TensorDataset(train, train_target)

    test_target = torch.tensor(test['Attack_type'].values.astype(np.float32))
    test = torch.tensor(test.drop('Attack_type', axis = 1).values.astype(np.float32))
    test_tensor = TensorDataset(test, test_target)
    return train_tensor , test_tensor, val_tensor

def get_edge_IIoTset(data_path: str = "./data"):

    train = pd.read_csv(data_path + '/train_edge_data.csv')
    test = pd.read_csv(data_path + '/test_edge_data.csv')

    train , global_val = train_test_split(train, test_size= 0.1, random_state= 42)

    val_target = torch.tensor(global_val['targets'].values.astype(np.float32))
    global_val = torch.tensor(global_val.drop('targets', axis = 1).values.astype(np.float32))
    val_tensor = TensorDataset(global_val, val_target)

    train_target = torch.tensor(train['targets'].values.astype(np.float32))
    train = torch.tensor(train.drop('targets', axis = 1).values.astype(np.float32))
    train_tensor = TensorDataset(train, train_target)

    test_target = torch.tensor(test['targets'].values.astype(np.float32))
    test = torch.tensor(test.drop('targets', axis = 1).values.astype(np.float32))
    test_tensor = TensorDataset(test, test_target)

    return train_tensor , test_tensor, val_tensor

def get_IoTIDS(data_path: str = "./data"):

    train = pd.read_csv(data_path + '/iotids_train_data_binary.csv')
    test = pd.read_csv(data_path + '/iotids_train_data_binary.csv')

    train , global_val = train_test_split(train, test_size= 0.1, random_state= 42)

    val_target = torch.tensor(global_val['Label'].values.astype(np.float32))
    global_val = torch.tensor(global_val.drop('Label', axis = 1).values.astype(np.float32))
    val_tensor = TensorDataset(global_val, val_target)

    train_target = torch.tensor(train['Label'].values.astype(np.float32))
    train = torch.tensor(train.drop('Label', axis = 1).values.astype(np.float32))
    train_tensor = TensorDataset(train, train_target)

    test_target = torch.tensor(test['Label'].values.astype(np.float32))
    test = torch.tensor(test.drop('Label', axis = 1).values.astype(np.float32))
    test_tensor = TensorDataset(test, test_target)

    return train_tensor , test_tensor, val_tensor

def get_Iomt(data_path: str = "./data"):

    train = pd.read_csv(data_path + '/iomt_train_data_binary.csv', low_memory= False)
    test = pd.read_csv(data_path + '/iomt_train_data_binary.csv', low_memory= False)

    train , global_val = train_test_split(train, test_size= 0.1, random_state= 42)

    val_target = torch.tensor(global_val['is_malicious'].values.astype(np.float32))
    global_val = torch.tensor(global_val.drop('is_malicious', axis = 1).values.astype(np.float32))
    val_tensor = TensorDataset(global_val, val_target)

    train_target = torch.tensor(train['is_malicious'].values.astype(np.float32))
    train = torch.tensor(train.drop('is_malicious', axis = 1).values.astype(np.float32))
    train_tensor = TensorDataset(train, train_target)

    test_target = torch.tensor(test['is_malicious'].values.astype(np.float32))
    test = torch.tensor(test.drop('is_malicious', axis = 1).values.astype(np.float32))
    test_tensor = TensorDataset(test, test_target)

    return train_tensor , test_tensor, val_tensor

def get_Iomt_flow(data_path: str = "./data"):

    train = pd.read_csv(data_path + '/IP-Based Flows Pre-Processed Train.csv', low_memory=False)
    test = pd.read_csv(data_path + '/IP-Based Flows Pre-Processed Test.csv', low_memory= False)

    train.drop("traffic", axis=1, inplace =True)
    test.drop("traffic", axis=1, inplace = True)

    train , global_val = train_test_split(train, test_size= 0.1, random_state= 42)

    val_target = torch.tensor(global_val['is_attack'].values.astype(np.float32))
    global_val = torch.tensor(global_val.drop('is_attack', axis = 1).values.astype(np.float32))
    val_tensor = TensorDataset(global_val, val_target)

    train_target = torch.tensor(train['is_attack'].values.astype(np.float32))
    train = torch.tensor(train.drop('is_attack', axis = 1).values.astype(np.float32))
    train_tensor = TensorDataset(train, train_target) 

    test_target = torch.tensor(test['is_attack'].values.astype(np.float32))
    test = torch.tensor(test.drop('is_attack', axis = 1).values.astype(np.float32))
    test_tensor = TensorDataset(test, test_target)

    return train_tensor , test_tensor, val_tensor

def partition_and_prepare_dataset(train_set, test_set, g_val_set ,num_clients ,batch_size, csv ,partition='iid', dir_alpha=None ,major_classes_num=0 ,val_ratio=0.1):
    if csv:
        partitioner = BasicPartitioner(get_all_labels(train_set) ,num_clients, partition=partition, dir_alpha=dir_alpha ,major_classes_num= major_classes_num, seed=2023)
    else:
        partitioner = VisionPartitioner(train_set.targets ,num_clients, partition=partition, dir_alpha=dir_alpha ,major_classes_num= major_classes_num, seed=2023)
    trainloaders =[]
    valloaders = []

    for client in range(num_clients):
        idx = partitioner.client_dict[client]
  


        trainset_ = Subset(train_set, idx)
        num_total = len(idx)
        num_val = int(val_ratio * num_total)
        num_train = num_total - num_val
        for_train, for_val = random_split(
            trainset_, [num_train, num_val], torch.Generator().manual_seed(2023)
        )
 
        
        trainloaders.append(
            DataLoader(for_train, batch_size=batch_size, shuffle=True)
        )
        valloaders.append(
            DataLoader(for_val, batch_size=batch_size, shuffle=False)
        )
        
    
    testloader = DataLoader(test_set, batch_size=batch_size)
    g_valset_loader = DataLoader(g_val_set, batch_size=batch_size)
    
    return trainloaders, valloaders, testloader, g_valset_loader 

    