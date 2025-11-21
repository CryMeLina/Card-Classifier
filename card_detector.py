import kagglehub
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import timm
from PIL import Image

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Download latest version
path = kagglehub.dataset_download("gpiosenka/cards-image-datasetclassification")


class PlayingCardDataset(Dataset):
    def __init__(self, data_dir, transform = None):
        self.data = ImageFolder(data_dir, transform = transform)
    def __len__(self):
        return len(self.data)
    def __getitem__(self,idx):
        return self.data[idx]


    @property
    def classes(self):
        return self.data.classes
    
#target_to_class = {v: k for k, v in ImageFolder(data_dir).class_to_idx.items()}
transform = transforms.Compose([transforms.Resize((128,128)), transforms.ToTensor()])


train_folder = path + '/train' 
val_folder = path + '/valid'   
test_folder = path + '/test'    

train_dataset = PlayingCardDataset(train_folder, transform=transform)
val_dataset = PlayingCardDataset(val_folder, transform=transform)
test_dataset = PlayingCardDataset(test_folder, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)



class SimpleCardClassifier(nn.Module):
    def __init__(self, num_classes=53):
        super(SimpleCardClassifier,self).__init__()
        self.base_model = timm.create_model('efficientnet_b0', pretrained=True)
        self.features = nn.Sequential(*list(self.base_model.children())[:-1])
        enet_out_size = 1280
        self.classifier = nn.Linear(enet_out_size, num_classes)

    def forward(self,x): 
        x = self.features(x)
        x = x.view(x.size(0), -1)  # ВЫРАВНИВАНИЕ - КРИТИЧЕСКИ ВАЖНО
        output = self.classifier(x)
        return output

# Инициализация
model = SimpleCardClassifier(num_classes=53)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Правильное устройство
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#print(f"Using device: {device}")
model = model.to(device)

# Обучение с исправлениями
num_epoch = 5
train_losses, val_losses = [], []


def predict_image(model, image_path, class_names):
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(tensor)
        _, pred = torch.max(outputs, dim=1)
        class_id = pred.item()

    return class_names[class_id]

# for epoch in range(num_epoch):
#     # Обучение
#     model.train()
#     running_loss = 0.0
#     for images, labels in train_loader:
#         images, labels = images.to(device), labels.to(device)  # ПЕРЕНЕСТИ ДАННЫЕ
        
#         optimizer.zero_grad()
#         outputs = model(images)
#         loss = criterion(outputs, labels)
#         loss.backward()
#         optimizer.step()    
#         running_loss += loss.item() * labels.size(0)
    
#     train_loss = running_loss / len(train_loader.dataset)
#     train_losses.append(train_loss)
    
#     # Валидация
#     model.eval()
#     running_loss = 0.0
#     with torch.no_grad():
#         for images, labels in val_loader:
#             images, labels = images.to(device), labels.to(device)  # ПЕРЕНЕСТИ ДАННЫЕ
#             outputs = model(images)
#             loss = criterion(outputs, labels)
#             running_loss += loss.item() * labels.size(0)
    
#     val_loss = running_loss / len(val_loader.dataset)
#     val_losses.append(val_loss)
    
#     print(f"Epoch {epoch+1}/{num_epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

# torch.save(model.state_dict(), 'model.pth')
def load_model(weights_path):
    model = SimpleCardClassifier(num_classes=53)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model


if __name__ == "__main__":
    # список классов — твой (замени своим)
    class_names = train_dataset.classes

    # 1. Загружаем модель
    model = load_model("model.pth")

    # 2. Делаем предсказание
    result = predict_image(model, "test3.jpg", class_names)

    print("Результат:", result)