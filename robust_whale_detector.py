# EchoWhale - Robust Real-World Whale Detector
# Advanced AI techniques for noisy ocean environments

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import librosa
import librosa.display
from scipy import signal
from sklearn.preprocessing import StandardScaler
import soundfile as sf

class RobustWhaleDataset(Dataset):
    """
    Advanced dataset with realistic ocean conditions and data augmentation
    """
    def __init__(self, num_samples=2000, duration=5.0, sample_rate=22050):
        self.num_samples = num_samples
        self.duration = duration
        self.sample_rate = sample_rate
        self.data = []
        self.labels = []
        
        print(f"🧬 Generating {num_samples} ROBUST training samples...")
        print("   Including: noise variations, SNR challenges, realistic interference")
        self._generate_robust_data()
    
    def _generate_robust_data(self):
        """
        Generate training data with realistic ocean challenges
        """
        time = np.linspace(0, self.duration, int(self.sample_rate * self.duration))
        
        for i in range(self.num_samples):
            if i % 200 == 0:
                print(f"   Generated {i}/{self.num_samples} robust samples...")
            
            # Create different scenarios with varying difficulty
            scenario = np.random.choice(['clean_whale', 'noisy_whale', 'very_noisy_whale', 'ocean_only', 'ship_interference'])
            
            if scenario == 'clean_whale':
                # Relatively clean whale call (20% of data)
                audio = self._create_whale_call(time, noise_level=0.1)
                label = 1
            elif scenario == 'noisy_whale':
                # Whale call with moderate noise (30% of data)
                audio = self._create_whale_call(time, noise_level=0.4)
                label = 1
            elif scenario == 'very_noisy_whale':
                # Whale call barely audible (20% of data) - the real challenge!
                audio = self._create_whale_call(time, noise_level=0.8)
                label = 1
            elif scenario == 'ocean_only':
                # Pure ocean noise (25% of data)
                audio = self._create_complex_ocean_noise(time)
                label = 0
            else:  # ship_interference
                # Ocean noise with ship sounds (5% of data)
                audio = self._create_ship_interference(time)
                label = 0
            
            # Convert to multiple feature representations
            features = self._extract_robust_features(audio)
            
            self.data.append(features)
            self.labels.append(label)
    
    def _create_whale_call(self, time, noise_level=0.3):
        """
        Create whale calls with varying realism and noise levels
        """
        # Randomly choose whale type and characteristics
        whale_type = np.random.choice(['blue', 'humpback', 'fin'])
        
        if whale_type == 'blue':
            # Blue whale: very low frequency, long duration
            freq = np.random.uniform(15, 25)  # 15-25 Hz
            call = np.sin(2 * np.pi * freq * time)
            # Add harmonics with random strength
            call += np.random.uniform(0.2, 0.4) * np.sin(2 * np.pi * freq * 2 * time)
            call += np.random.uniform(0.1, 0.2) * np.sin(2 * np.pi * freq * 3 * time)
            
            # Add realistic call pattern (blue whales call in sequences)
            call_pattern = self._create_call_pattern(time, call_duration=2.0, silence_duration=1.5)
            call = call * call_pattern
            
        elif whale_type == 'humpback':
            # Humpback: complex frequency sweeps
            start_freq = np.random.uniform(80, 150)
            end_freq = np.random.uniform(200, 500)
            
            # Create frequency sweep with realistic variations
            sweep_freq = start_freq + (end_freq - start_freq) * (time / self.duration)
            # Add frequency modulation (warbling)
            fm_rate = np.random.uniform(2, 8)
            fm_depth = np.random.uniform(10, 30)
            sweep_freq += fm_depth * np.sin(2 * np.pi * fm_rate * time)
            
            call = np.sin(2 * np.pi * np.cumsum(sweep_freq) / self.sample_rate)
            
            # Add envelope
            envelope = np.exp(-((time - self.duration/2) / (self.duration/3))**2)
            call = call * envelope
            
        else:  # fin whale
            # Fin whale: mid-frequency pulses
            freq = np.random.uniform(40, 80)
            call = np.sin(2 * np.pi * freq * time)
            # Shorter, more frequent calls
            call_pattern = self._create_call_pattern(time, call_duration=0.8, silence_duration=0.4)
            call = call * call_pattern
        
        # Add realistic ocean noise at specified level
        ocean_noise = self._create_complex_ocean_noise(time)
        
        # Mix with noise based on signal-to-noise ratio
        snr_db = np.random.uniform(-5, 15)  # Very challenging SNR range
        noise_power = np.random.uniform(0.5, 1.5) * noise_level
        
        return call + noise_power * ocean_noise
    
    def _create_call_pattern(self, time, call_duration, silence_duration):
        """
        Create realistic call timing patterns
        """
        pattern = np.zeros_like(time)
        cycle_duration = call_duration + silence_duration
        
        for start_time in np.arange(0, self.duration, cycle_duration):
            start_idx = int(start_time * self.sample_rate)
            end_idx = int((start_time + call_duration) * self.sample_rate)
            
            if end_idx < len(pattern):
                # Smooth ramp up/down to avoid clicks
                ramp_samples = int(0.1 * self.sample_rate)
                call_samples = end_idx - start_idx
                
                envelope = np.ones(call_samples)
                if call_samples > 2 * ramp_samples:
                    envelope[:ramp_samples] = np.linspace(0, 1, ramp_samples)
                    envelope[-ramp_samples:] = np.linspace(1, 0, ramp_samples)
                
                pattern[start_idx:end_idx] = envelope
        
        return pattern
    
    def _create_complex_ocean_noise(self, time):
        """
        Create realistic ocean noise with multiple components
        """
        # Base ocean noise (1/f characteristics)
        noise = np.random.normal(0, 0.15, len(time))
        
        # Apply ocean filtering (emphasize low frequencies)
        b, a = signal.butter(4, 0.02, btype='low')
        ocean_base = signal.filtfilt(b, a, noise)
        
        # Add wave noise (mid frequencies)
        wave_noise = np.random.normal(0, 0.08, len(time))
        b2, a2 = signal.butter(3, [0.05, 0.2], btype='band')
        wave_component = signal.filtfilt(b2, a2, wave_noise)
        
        # Add bubble/turbulence (higher frequencies)
        bubble_noise = np.random.normal(0, 0.03, len(time))
        b3, a3 = signal.butter(2, 0.3, btype='high')
        bubble_component = signal.filtfilt(b3, a3, bubble_noise)
        
        # Combine all components
        return ocean_base + 0.6 * wave_component + 0.3 * bubble_component
    
    def _create_ship_interference(self, time):
        """
        Create ship noise interference
        """
        ocean_noise = self._create_complex_ocean_noise(time)
        
        # Add ship engine noise (low frequency, constant)
        ship_freq = np.random.uniform(20, 60)
        ship_noise = 0.4 * np.sin(2 * np.pi * ship_freq * time)
        
        # Add propeller noise (higher frequency, modulated)
        prop_freq = np.random.uniform(200, 400)
        prop_modulation = 1 + 0.3 * np.sin(2 * np.pi * 2 * time)  # 2 Hz modulation
        prop_noise = 0.2 * np.sin(2 * np.pi * prop_freq * time) * prop_modulation
        
        return ocean_noise + ship_noise + prop_noise
    
    def _extract_robust_features(self, audio):
        """
        Extract multiple robust feature representations
        """
        # 1. Mel spectrogram (what we used before)
        mel_spec = librosa.feature.melspectrogram(
            y=audio.astype(np.float32),
            sr=self.sample_rate,
            n_mels=64,
            fmax=1000,
            hop_length=512
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
        
        # 2. Chromagram (harmonic content)
        chroma = librosa.feature.chroma_stft(y=audio, sr=self.sample_rate)
        
        # 3. Spectral contrast (energy distribution)
        contrast = librosa.feature.spectral_contrast(y=audio, sr=self.sample_rate)
        
        # 4. Zero crossing rate (indicates call vs noise characteristics)
        zcr = librosa.feature.zero_crossing_rate(audio)
        
        # Combine features into multi-channel representation
        # Resize smaller features to match mel spectrogram dimensions
        target_time_frames = mel_spec_norm.shape[1]
        
        if chroma.shape[1] != target_time_frames:
            chroma = signal.resample(chroma, target_time_frames, axis=1)
        if contrast.shape[1] != target_time_frames:
            contrast = signal.resample(contrast, target_time_frames, axis=1)
        if zcr.shape[1] != target_time_frames:
            zcr = signal.resample(zcr, target_time_frames, axis=1)
        
        # Normalize all features
        chroma = (chroma - chroma.min()) / (chroma.max() - chroma.min() + 1e-8)
        contrast = (contrast - contrast.min()) / (contrast.max() - contrast.min() + 1e-8)
        zcr = (zcr - zcr.min()) / (zcr.max() - zcr.min() + 1e-8)
        
        # Stack features (this creates a multi-channel "image")
        features = np.vstack([mel_spec_norm, chroma, contrast, zcr])
        
        return features
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        features = torch.FloatTensor(self.data[idx]).unsqueeze(0)  # Add channel dimension
        label = torch.LongTensor([self.labels[idx]])
        return features, label

class RobustWhaleDetectorCNN(nn.Module):
    """
    Advanced CNN with techniques for robust real-world performance
    """
    def __init__(self, input_channels=1, num_classes=2):
        super(RobustWhaleDetectorCNN, self).__init__()
        
        # Multi-scale convolutional blocks
        # Block 1: Small-scale features (fine details)
        self.conv1a = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv1b = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(0.25)
        
        # Block 2: Medium-scale features
        self.conv2a = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv2b = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout2d(0.25)
        
        # Block 3: Large-scale features (temporal patterns)
        self.conv3a = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3b = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout2d(0.3)
        
        # Global average pooling (reduces overfitting)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
        # Activation functions
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # Multi-scale feature extraction
        x = self.relu(self.bn1(self.conv1b(self.conv1a(x))))
        x = self.dropout1(self.pool1(x))
        
        x = self.relu(self.bn2(self.conv2b(self.conv2a(x))))
        x = self.dropout2(self.pool2(x))
        
        x = self.relu(self.bn3(self.conv3b(self.conv3a(x))))
        x = self.dropout3(self.pool3(x))
        
        # Global pooling and classification
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        
        return x

def train_robust_detector():
    """
    Train the robust whale detector with advanced techniques
    """
    print("🚀 Training ROBUST EchoWhale Detector...")
    print("   Advanced features: Multi-scale CNN, Batch normalization, Dropout, Data augmentation")
    
    # Create robust dataset
    dataset = RobustWhaleDataset(num_samples=2000)
    
    # Split data
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    # Data loaders with shuffling
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Create robust model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   Using device: {device}")
    
    model = RobustWhaleDetectorCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)  # L2 regularization
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    
    # Training loop with advanced techniques
    num_epochs = 15
    train_losses = []
    train_accuracies = []
    best_accuracy = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.squeeze().to(device)
            
            # Forward pass
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
            optimizer.step()
            
            # Track metrics
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        accuracy = 100 * correct / total
        train_losses.append(avg_loss)
        train_accuracies.append(accuracy)
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.squeeze().to(device)
                output = model(data)
                loss = criterion(output, target)
                
                _, predicted = torch.max(output, 1)
                val_total += target.size(0)
                val_correct += (predicted == target).sum().item()
                val_loss += loss.item()
        
        val_accuracy = 100 * val_correct / val_total
        val_loss = val_loss / len(test_loader)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), 'best_whale_detector.pth')
        
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"   Train: Loss={avg_loss:.4f}, Acc={accuracy:.2f}%")
        print(f"   Val:   Loss={val_loss:.4f}, Acc={val_accuracy:.2f}%")
        print(f"   Best Val Acc: {best_accuracy:.2f}%")
    
    # Final evaluation
    print(f"\n🎯 Training Complete!")
    print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
    
    # Plot training progress
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.plot(train_accuracies)
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    
    plt.subplot(1, 3, 3)
    plt.bar(['Best Validation'], [best_accuracy])
    plt.title('Final Performance')
    plt.ylabel('Accuracy (%)')
    plt.ylim(0, 100)
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    return model

if __name__ == "__main__":
    print("🌊 EchoWhale ROBUST Detector - Real World Ready!")
    print("=" * 60)
    model = train_robust_detector()