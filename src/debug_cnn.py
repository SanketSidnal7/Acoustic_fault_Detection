import torch
import torch.nn as nn

class AcousticCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 8))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = AcousticCNN()

print("MODEL:", model)

print("\nREGISTERED MODULES:")
for name, module in model.named_modules():
    print(name, ":", type(module).__name__)

print("\nTRAINABLE PARAMETERS:")
for name, parameter in model.named_parameters():
    print(name, parameter.shape)

total = sum(p.numel() for p in model.parameters())

print("\nTOTAL PARAMETERS:", total)

assert total > 0, "Model has no parameters!"

# Test a dummy input
dummy = torch.randn(2, 1, 64, 313)
output = model(dummy)

print("\nINPUT SHAPE:", dummy.shape)
print("OUTPUT SHAPE:", output.shape)

print("\nCNN DIAGNOSTIC SUCCESSFUL!")