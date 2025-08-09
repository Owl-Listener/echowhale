# EchoWhale - Our First Neural Network for Whale Detection
# Building a CNN to recognize whale calls in spectrograms

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import librosa
from scipy import signal

class WhaleCallDataset(Dataset):
    """
    Creates a dataset of whale calls and non-whale sounds for training
    """
    def __init__(self, num_samples=1000, duration=3.0, sample_rate=22050):
        """
        Generate synthetic training data
        """
        self.num_samples = num_samples
        self.duration = duration 
        self.sample_rate = sample_rate
        self.data = []
        self.labels = []
        
        print(f"🐋 Generating {num_samples} training samples...")
        self._generate_data()
        
    def _generate_data(self):
        """
        Create whale calls and ocean noise for training
        """
        time = np.linspace(0, self.duration, int(self.sample_rate * self.duration))
        
        for i in range(self.num_samples):
            if i % 100 == 0:
                print(f"   Generated {i}/{self.num_samples} samples...")
                
            # 50% whale calls, 50% ocean noise
            if i < self.num_samples // 2:
                # Generate whale call
                audio = self._create_whale_call(time)
                label = 1  # Whale present
            else:
                # Generate ocean noise only
                audio = self._create_ocean_noise(time)
                label = 0  # No whale
            
            # Convert to spectrogram (what the CNN will see)
            spectrogram = self._audio_to_spectrogram(audio)
            
            self.data.append(spectrogram)
            self.labels.append(label)
    
    def _create_whale_call(self, time):
        """
        Create a whale call with some ocean noise
        """
        # Random whale type
        if np.random.random() < 0.5:
            # Blue whale style (low frequency pulses)
            freq = np.random.uniform(15, 30)  # 15-30 Hz
            whale_call = np.sin(2 * np.pi * freq * time)
            # Add harmonics
            whale_call += 0.3 * np.sin(2 * np.pi * freq * 2 * time)
            # Add pulse pattern
            pulse_pattern = np.where((time % 1.0) < 0.4, 1, 0)
            whale_call = whale_call * pulse_pattern
        else:
            # Humpback style (frequency sweep)
            start_freq = np.random.uniform(80, 120)
            end_freq = np.random.uniform(200, 400)
            sweep_freq = start_freq + (end_freq - start_freq) * (time / self.duration)
            whale_call = np.sin(2 * np.pi * sweep_freq * time)
            # Add envelope
            envelope = np.exp(-((time - self.duration/2) / (self.duration/3))**2)
            whale_call = whale_call * envelope
        
        # Add ocean noise
        ocean_noise = self._create_ocean_noise(time)
        
        # Mix whale call with noise (whale is stronger)
        return whale_call + 0.3 * ocean_noise
    
    def _create_ocean_noise(self, time):
        """
        Create realistic ocean background noise
        """
        # Random noise
        noise = np.random.normal(0, 0.1, len(time))
        # Filter to make it sound like ocean (low-pass)
        b, a = signal.butter(3, 0.01, btype='low')
        noise = signal.filtfilt(b, a, noise)
        return noise
    
    def _audio_to_spectrogram(self, audio):
        """
        Convert audio to spectrogram (image that CNN can process)
        """
        # Use librosa to create mel spectrogram
        spectrogram = librosa.feature.melspectrogram(
            y=audio.astype(np.float32),
            sr=self.sample_rate,
            n_mels=64,  # 64 frequency bins
            fmax=1000   # Focus on 0-1000 Hz (whale frequency range)
        )
        
        # Convert to log scale (dB)
        spectrogram = librosa.power_to_db(spectrogram, ref=np.max)
        
        # Normalize to 0-1 range
        spectrogram = (spectrogram - spectrogram.min()) / (spectrogram.max() - spectrogram.min())
        
        return spectrogram
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # Convert to PyTorch tensors
        spectrogram = torch.FloatTensor(self.data[idx]).unsqueeze(0)  # Add channel dimension
        label = torch.LongTensor([self.labels[idx]])
        return spectrogram, label

class WhaleDetectorCNN(nn.Module):
    """
    Our Convolutional Neural Network for whale detection
    """
    def __init__(self):
        super(WhaleDetectorCNN, self).__init__()
        
        # First convolutional layer: looks for basic patterns
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        # Second convolutional layer: looks for more complex patterns
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Third convolutional layer: even more complex patterns
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Fully connected layers: make the final decision
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 8 * 16, 128)  # Adjust based on input size
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 2)  # 2 classes: whale or no whale
        
    def forward(self, x):
        """
        Forward pass: how data flows through the network
        """
        # Apply convolutional layers
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        
        # Flatten and apply fully connected layers
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

def train_whale_detector():
    """
    Train our whale detection neural network
    """
    print("🧠 Building EchoWhale Neural Network...")
    
    # Create dataset
    dataset = WhaleCallDataset(num_samples=1000)
    
    # Split into train/test
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Create the neural network
    model = WhaleDetectorCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("🚀 Starting training...")
    
    # Training loop
    num_epochs = 10
    train_losses = []
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            target = target.squeeze()  # Remove extra dimension
            
            # Forward pass
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Track accuracy
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        accuracy = 100 * correct / total
        train_losses.append(avg_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.2f}%")
    
    # Test the model
    print("\n🎯 Testing the model...")
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            target = target.squeeze()
            output = model(data)
            _, predicted = torch.max(output, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    test_accuracy = 100 * correct / total
    print(f"🎉 Final Test Accuracy: {test_accuracy:.2f}%")
    
    # Plot training progress
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.bar(['Test Accuracy'], [test_accuracy])
    plt.title('Model Performance')
    plt.ylabel('Accuracy (%)')
    plt.ylim(0, 100)
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    return model

if __name__ == "__main__":
    # Train our whale detector
    model = train_whale_detector()
    print("✅ EchoWhale AI training complete!")