import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import pandas as pd
from safetensors.torch import save_model

# Configuración del dispositivo (GPU o CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("--- 1. PREPARACIÓN DE LOS DATOS ---")
# Cargar el dataset de vinos desde Hugging Face
raw_dataset = load_dataset("codesignal/wine-quality", split="red")
df = pd.DataFrame(raw_dataset)

# Separar características (X) y la variable objetivo (y: calidad del vino)
X_np = df.drop(columns=["quality"]).values.astype("float32")
y_np = df["quality"].values.astype("float32")

# Normalización de los datos (Media 0, Desviación Estándar 1)
X_mean = X_np.mean(axis=0)
X_std = X_np.std(axis=0)
X_normalized = (X_np - X_mean) / X_std

X_tensor = torch.tensor(X_normalized, dtype=torch.float32)
y_tensor = torch.tensor(y_np, dtype=torch.float32).unsqueeze(1)


# Dataset personalizado de PyTorch
class WineDataset(Dataset):
    def __init__(self, x_data, y_data):
        self.x = x_data
        self.y = y_data

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


train_dataset = WineDataset(X_tensor, y_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)


print("\n--- 2. DEFINICIÓN DE LA ARQUITECTURA DE LA RED NEURONAL ---")
class WineMLPModel(nn.Module):
    def __init__(self, input_dim):
        super(WineMLPModel, self).__init__()
        self.l1 = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        self.l2 = nn.Sequential(
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
        )
        self.fc = nn.Linear(16, 1)

        nn.init.kaiming_normal_(self.l1[0].weight, mode="fan_out", nonlinearity="relu")
        nn.init.kaiming_normal_(self.l2[0].weight, mode="fan_out", nonlinearity="relu")
        nn.init.kaiming_normal_(self.fc.weight, mode="fan_out", nonlinearity="linear")
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x):
        x = self.l1(x)
        x = self.l2(x)
        x = self.fc(x)
        return x


input_dim = X_tensor.shape[1]
model = WineMLPModel(input_dim).to(device)


print("\n--- 3. CICLO DE ENTRENAMIENTO (TRAINING LOOP) ---")
epochs = 500
lr = 1e-2

loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)

for epoch in range(epochs):
    model.train()
    train_loss = 0.0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = loss_fn(outputs, batch_y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Época [{epoch + 1}/{epochs}], Pérdida MSE: {train_loss:.4f}")


print("\n--- 4. GUARDADO DEL MODELO EN FORMATO SAFETENSORS ---")
# Ruta/nombre del archivo donde se guardarán los pesos entrenados
model_path = "wine_quality_model.safetensors"

# Guarda los pesos del modelo en formato .safetensors
save_model(model, model_path)
print(f"¡Modelo guardado exitosamente en '{model_path}'!")