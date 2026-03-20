import torch
import torch.nn as nn
import torch.nn.functional as F


import random
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score, roc_auc_score





class MnistModel(nn.Module):
    def __init__(self):
        super(MnistModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
class Cifar10Model(nn.Module):
    def __init__(self):
        super(Cifar10Model, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=0)   
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)   
        self.max_pool = nn.MaxPool2d(2)                      
        self.fc1 = nn.Linear(64 * 7 * 7, 10)                                   

    def forward(self, x):
        x = self.max_pool(F.relu(self.conv1(x)))
        x = self.max_pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        
        return x

class UnswModel(nn.Module): 
    def __init__(self, input_size=186, hidden1_size=32, hidden2_size=16, output_size=1, dropout_prob=0.3):
        super(UnswModel, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)
        self.fc3 = nn.Linear(hidden2_size, output_size)
        
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x
    
class IoTIDSModel(nn.Module): 
    def __init__(self, input_size=75, hidden1_size=32, hidden2_size=16, output_size=1, dropout_prob=0.2):
        super(IoTIDSModel, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)
        self.fc3 = nn.Linear(hidden2_size, output_size)
        
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x
    
class IomtModel(nn.Module): 
    def __init__(self, input_size=23, hidden1_size=64, hidden2_size=32, output_size=1, dropout_prob=0.2):
        super(IomtModel, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)
        self.fc3 = nn.Linear(hidden2_size, output_size)
        
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x
    
class IomtModelFlow(nn.Module): 
    def __init__(self, input_size=30, hidden1_size=64, hidden2_size=32, output_size=1, dropout_prob=0.2):
        super(IomtModelFlow, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)
        self.fc3 = nn.Linear(hidden2_size, output_size)
        
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x
    

class CicIoT(nn.Module): 
    def __init__(self, input_size=46, hidden1_size=32, hidden2_size=16, output_size=1, dropout_prob=0.4):
        super(CicIoT, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)
        self.fc3 = nn.Linear(hidden2_size, output_size)
        
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x
    
class CicIoMT(nn.Module): 
    def __init__(self, input_size=44, hidden1_size=128, hidden2_size=64, output_size=1, dropout_prob=0.4):
        super(CicIoMT, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)
        self.fc3 = nn.Linear(hidden2_size, output_size)
        
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
     
        x = self.fc3(x)
        
        return x
    
class N_biot(nn.Module): 
    def __init__(self, input_size=115, hidden1_size=32, hidden2_size=16, output_size=1, dropout_prob=0.3):
        super(N_biot, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)
        self.fc3 = nn.Linear(hidden2_size, output_size)
        
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
     
        x = self.fc3(x)
        
        return x


class CicIDS(nn.Module): 
    def __init__(self, input_size=55, hidden1_size=16, hidden2_size=10, output_size=1, dropout_prob=0.5):
        super(CicIDS, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)
        self.fc3 = nn.Linear(hidden2_size, output_size)

        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)        
        return x

    
class EdgeIIoTModel(nn.Module): 
    def __init__(self, input_size=95, hidden1_size=40, hidden2_size=20, output_size=1, dropout_prob=0.5):
        super(EdgeIIoTModel, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)
        self.fc3 = nn.Linear(hidden2_size, output_size)

        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x
    

def validate(net, criterion, validloader, device):
    net.eval()
    total_loss = 0.0
    with torch.no_grad():
        for data, labels in validloader:
            #data, labels = data.to(device), labels.to(device)
            data, labels = data.to(device), labels.view(-1, 1).to(device)
            predict = net(data)
            loss = criterion(predict, labels)
            total_loss += loss.item()

    return total_loss / len(validloader)

def train(net, criterion, trainloader, validloader, optimizer, epsilon ,device):
    start_time = time.time()  # Record the start time
    i = 0
    best_val_loss = float('inf')
    net.to(device)
    while True:
        for data, labels in trainloader:
            i += 1
            net.train()
            #data, labels = data.to(device), labels.to(device)
            data, labels = data.to(device), labels.view(-1, 1).to(device)
            #print(data)
            optimizer.zero_grad()
            predict = net(data)
            loss = criterion(predict, labels) 
            loss.backward()
            optimizer.step()

            # Check if the elapsed time has reached the maximum time
            
        # Validate the model on the validation set
        val_loss = validate(net, criterion, trainloader, device)
        #print(val_loss)
        # Check for convergence
        if abs(val_loss - best_val_loss) <=  epsilon:
            end_time = time.time()
            elapsed_time = end_time - start_time
            return elapsed_time

        best_val_loss = min(best_val_loss, val_loss)

    

def evaluate_model(model, dataloader, device, task_type, loss_fn):
    model.eval() 
    y_true = []
    y_pred_prob = []
    total_loss = 0
    model.to(device)
    with torch.no_grad():
        for inputs, labels in dataloader:
            #inputs, labels = inputs.to(device), labels.to(device)
            inputs, labels = inputs.to(device), labels.view(-1, 1).to(device)
            outputs = model(inputs)
            #loss = loss_fn(outputs, labels.view(-1))
            loss = loss_fn(outputs, labels)
            outputs = torch.sigmoid(model(inputs))
            total_loss += loss.item()

            y_true.extend(labels.cpu().numpy())
            y_pred_prob.extend(outputs.cpu().numpy())

    if task_type == 'binary':
        y_pred = [1 if x > 0.5 else 0 for x in y_pred_prob]  # Convert probabilities to binary predictions
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=1)
        recall = recall_score(y_true, y_pred, zero_division=1)
        f1 = f1_score(y_true, y_pred, zero_division=1)
        b_accuracy = balanced_accuracy_score(y_true, y_pred)
        try:
            roc_auc = roc_auc_score(y_true, y_pred_prob)
        except:
            roc_auc = 0

        total_loss = total_loss/len(dataloader) if len(dataloader)!=0 else total_loss
        
        return accuracy, precision, recall, f1, total_loss
    
    elif task_type == 'multiclass':
        y_pred = [torch.argmax(torch.tensor(pred)) for pred in y_pred_prob]  # Convert probabilities to class predictions

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=1)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=1)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=1)

        return accuracy, precision, recall, f1, total_loss/ len(dataloader)
    else:
        raise ValueError("Invalid task_type. Please specify either 'binary' or 'multiclass'.")

