import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import random_split
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn as nn


def dataloader(train_dataset, test_dataset):
    batch_size = 50

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=len(test_dataset),
        shuffle=True
    )
    print(f'training has:{len(train_loader)} batch of data!')
    print(f'testing has:{len(test_loader)} batch of data!')
    return train_loader, test_loader


def load_data():
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

    train_dataset = torchvision.datasets.MNIST(root="./data/mnist", train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root="./data/mnist", train=False, download=True, transform=transform)

    print("The number of training data:", len(train_dataset))
    print("The number of testing data:", len(test_dataset))

    return dataloader(train_dataset, test_dataset)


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


def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    learning_rate = 0.0005
    #KEEP: 10 epochs, increased from 3-->5
    epochs = 10

    train_loader, test_loader = load_data()

    model = ConvNet().to(device)  # Instantiate this class
    lossFun = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # --- TEST: reduce the learning rate by a factor of 0.75 every two epochs.
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.75)

    best_accuracy = 0.0
    best_model_path = 'Level_1_Best_Model.pth'

    for epoch in range(epochs):
        #initializes counters for calculating epoch-level training metrics
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_samples = 0

        #initializes counters for calculating metrics every 100 batches
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        model.train()  # The model starts the training step.

        for i, data in enumerate(train_loader):
            features = data[0].to(device)
            labels = data[1].to(device)

            #clears gradients before calculating new gradients
            optimizer.zero_grad()

            preds = model(features)
            loss = lossFun(preds, labels)

            loss.backward()  # Back-propagation
            optimizer.step()

            #calculates the number of correct predictions in the batch
            _, predicted = torch.max(preds, 1)
            correct = (predicted == labels).sum().item()
            total = labels.size(0)

            #accumulates loss and correct predictions across the entire epoch
            epoch_loss += loss.item() * total
            epoch_correct += correct
            epoch_samples += total

            #accumulates loss and correct predictions for the current 100-batch interval
            running_loss += loss.item() * total
            running_correct += correct
            running_samples += total

            if i % 100 == 99:
                print(
                    f'epoch:{epoch+1},index of train:{i+1},loss:{(running_loss/running_samples):.6f},acc:{(running_correct/running_samples):.2%}')
                running_loss = 0.0
                running_correct = 0
                running_samples = 0

        # calculates average training loss and accuracy across the entire epoch
        train_loss = epoch_loss / epoch_samples
        train_accuracy = epoch_correct / epoch_samples

        # prints the final training metrics for the epoch
        print(
            f'epoch:{epoch+1},training loss:{train_loss:.6f},training accuracy:{train_accuracy:.2%}'
        )

        # --- TEST: update the learning rate after each epoch; StepLR applies the 0.75 reduction every two epochs.
        scheduler.step()

        # switches the model to evaluation mode and disables gradient calculations
        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            num_correct = 0
            num_samples = 0

            for val_features, val_labels in test_loader:

                # Evaluate valset performance
                val_features = val_features.to(device)
                val_labels = val_labels.to(device)
                valiprediction = model(val_features)

                # calculates validation loss and accumulates the number of correct predictions
                loss = lossFun(valiprediction, val_labels)
                val_loss += loss.item() * val_labels.size(0)

                _, val_predicted = torch.max(valiprediction, dim=1)
                num_correct += (val_predicted == val_labels).sum().item()
                num_samples += len(val_labels)

            # calculates average validation loss and accuracy across the validation set
            val_loss = val_loss / num_samples
            val_accuracy = num_correct / num_samples

            # prints validation metrics for the epoch
            print(
                f'epoch:{epoch+1},validation loss:{val_loss:.6f},validation accuracy:{val_accuracy:.2%}'
            )

            # saves the best model checkpoint when validation accuracy improves
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_accuracy': best_accuracy
                }, best_model_path)
                print("Best model saved with accuracy:", best_accuracy)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # loads the best saved checkpoint and restores the model parameters
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])

    model.eval()
    model.to(device)

    with torch.no_grad():
        num_correct = 0
        num_samples = 0
        for test_features, test_labels in test_loader:
            test_features = test_features.to(device)
            test_labels = test_labels.to(device)
            test_pred = model(test_features)

            values, test_indexes = torch.max(test_pred, axis=1)

            num_correct += (test_indexes == test_labels).sum().item()
            num_samples += len(test_labels)
        print("Accuracy:", num_correct / num_samples)


if __name__ == '__main__':
    main()
