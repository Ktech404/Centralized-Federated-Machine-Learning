import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import random_split, DataLoader
import torch.nn.functional as F
import torch.nn as nn
import copy
import random

# --- TEST: import the isolated malicious-client attack function.
from malicious_client import generate_malicious_update

# --- TEST: import the client anomaly detection function.
from malicious_detection import detect_malicious_clients


class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()

        # Convolutional layers
        # --- TEST: increase the number of convolutional filters and reduce kernel sizes to 3x3.
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)

        # Fully connected layers
        # --- TEST: update the input size to match the new convolutional output dimensions (32*5*5=800).
        self.fc1 = nn.Linear(32 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

        #KEEP: Dropout
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x):
        # First convolutional block
        x = self.pool(F.relu(self.conv1(x)))

        # Second convolutional block
        x = self.pool(F.relu(self.conv2(x)))

        # Flatten
        x = torch.flatten(x, 1)

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)

        return x


# Load data (each client will load its own data in a real FL scenario)
def load_data(transform, datasets='MNIST'):
    if datasets == 'MNIST':
        train_dataset = torchvision.datasets.MNIST(
            root="./data/mnist", train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.MNIST(
            root="./data/mnist", train=False, download=True, transform=transform)
    else:
        train_dataset = torchvision.datasets.CIFAR10(
            root="./data/cifar-10-python", train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.CIFAR10(
            root="./data/cifar-10-python", train=False, download=True, transform=transform)

    return train_dataset, test_dataset


# Split the dataset into 'n_clients' partitions
def partition_dataset(dataset, n_clients=10):
    split_size = len(dataset) // n_clients
    return random_split(dataset, [split_size] * n_clients)


# define the client-side local training here
def client_update(client_model, optimizer, train_loader, device, epochs=1):
    client_model.train()
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)

            optimizer.zero_grad()
            output = client_model(data)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()


# define the server-side aggregation of client models here
def server_aggregate(global_model, client_models):
    global_dict = global_model.state_dict()

    for key in global_dict.keys():
        global_dict[key] = torch.stack([client_model.state_dict()[key] for client_model in client_models], dim=0).mean(dim=0)

    global_model.load_state_dict(global_dict)


# Test model on test dataset
def test_model(model, test_loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for data, labels in test_loader:
            data, labels = data.to(device), labels.to(device)
            output = model(data)
            _, predicted = torch.max(output, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total


# Federated Learning process
def federated_learning(n_clients, global_epochs, local_epochs):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Set up the data transformation and load dataset
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_dataset, test_dataset = load_data(transform)

    # Partition the dataset for each client
    client_datasets = partition_dataset(train_dataset, n_clients)
    client_loaders = [DataLoader(dataset, batch_size=50, shuffle=True) for dataset in client_datasets] # TODO: change the batch size here
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False) # TODO: change the batch size here

    # Initialize global model and n_clients client models
    global_model = ConvNet().to(device)
    client_models = [copy.deepcopy(global_model) for _ in range(n_clients)]

    # --- TEST: randomly select one malicious client for the entire experiment.
    malicious_client_idx=random.randrange(n_clients)

    # Optimizers for client models
    optimizers = [torch.optim.Adam(model.parameters(), lr=0.0005) for model in client_models] # TODO: change the learning rate here for each client model

   
   
   
    # Federated Learning process
    for global_epoch in range(global_epochs):
        print(f'Global Epoch {global_epoch + 1}/{global_epochs}')

        # TO synchronize every client with the latest global model before local training.
        for client_model in client_models:
            client_model.load_state_dict(global_model.state_dict())

        
        # --- TEST: randomly selected client behaves normally in round 1 and attacks from round 2 onward.
        for client_idx in range(n_clients):
            if client_idx==malicious_client_idx and global_epoch>=1:
                malicious_state_dict=generate_malicious_update(
                    global_model.state_dict(),
                    client_datasets[client_idx],
                    device
                )
                client_models[client_idx].load_state_dict(malicious_state_dict)
            else:
                client_update(client_models[client_idx],optimizers[client_idx],client_loaders[client_idx],device,local_epochs)

        # --- TEST: detect anomalous client submissions before server aggregation.
        client_state_dicts=[client_model.state_dict() for client_model in client_models]
        flagged_clients,scores,threshold=detect_malicious_clients(
            global_model.state_dict(),
            client_state_dicts
        )

        print(f'Detection threshold: {threshold:.6f}')
        for client_idx,score in enumerate(scores):
            status="FLAGGED" if client_idx in flagged_clients else "ACCEPTED"
            print(f'Client {client_idx}: score={score:.6f} [{status}]')

        # --- TEST: exclude flagged clients from FedAvg.
        accepted_models=[
            client_models[client_idx]
            for client_idx in range(n_clients)
            if client_idx not in flagged_clients
        ]

        if accepted_models:
            server_aggregate(global_model,accepted_models)
        else:
            print("No accepted clients. Global model unchanged.")


        # Evaluate global model on test dataset
        test_accuracy = test_model(global_model, test_loader, device)
        print(f'Global Model Test Accuracy after round {global_epoch + 1}: {test_accuracy:.4f}')

    # Save the final global model
    torch.save(global_model.state_dict(), 'Level_3_model.pth')
    print("Federated learning process completed.")


if __name__ == '__main__':
    federated_learning(n_clients=10, global_epochs=10, local_epochs=1)
