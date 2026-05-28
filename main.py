import torch.nn as nn
import torch.optim
import torch
from torch.distributed.tensor.parallel import loss_parallel

from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
from torchvision.models.video.resnet import model_urls
from torchvision.transforms import v2
val_dataset = datasets.CIFAR10(
    download=True,
    root="./data",
    train=False,
    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)
loader_eval = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0

)
training_dataset = datasets.CIFAR10(
    download=True,
    root="./data",
    train=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)
print("loaded data")
img, label = training_dataset[0]

loader = DataLoader(
    training_dataset,
    num_workers=4,
    batch_size=32,
    shuffle = True,
)
print("created data loader")
class Model(nn.Module):
    def __init__(self, num_layers, layer_size, input_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, layer_size)
        self.ReLU1 = nn.ReLU()
        self.layers = nn.Sequential(self.layer1, self.ReLU1 )
        for i in range(num_layers):
            self.layes.append(nn.Dropout(p=0.2))
            self.layers.append(nn.Linear(layer_size, layer_size))
            self.layers.append(nn.ReLU())
        self.layers.append(nn.Linear(layer_size,10))
    def forward(self, x):
        return self.layers(x)
if __name__ == '__main__':
    my_model = Model(8,12,3072)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(my_model.parameters(), lr=1e-3)
    num_epochs = 10
    print("instantiated model")
    for epoch in range(num_epochs):
        for data in loader:

            img, label = data
            img_flat = torch.flatten(img, start_dim=1)
            output = my_model(img_flat)
            loss = loss_fn(output, label)
            if num_epochs % 100 == 0:
                print(f"Current Epoch: {epoch}")
            # print(f"loss is {loss}")
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    true_predictions = 0
    my_model.eval()
    total_imgs = 0
    with torch.no_grad():
        for data in loader_eval:
            imgs, labels = data
            total_imgs += len(imgs)

            imgs_flat = torch.flatten(imgs, start_dim=1)
            predictions = torch.argmax(my_model(imgs_flat), dim=1)
            true_predictions += (predictions == labels).sum().item()
    print(f"The final accuracy is {true_predictions/total_imgs}%")


