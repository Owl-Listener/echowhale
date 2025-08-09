# EchoWhale - Exploring Whale Sounds
# Our first step: understanding audio data

import numpy as np
import matplotlib.pyplot as plt
import librosa
from scipy import signal

def explore_audio_basics():
    """
    Let's understand what audio looks like as data
    """
    print("🐋 Welcome to EchoWhale!")
    print("Let's explore how we turn whale sounds into AI-readable data...")
    
    # Create a simple synthetic "whale call" to understand the concepts
    # Real whale calls are low frequency (around 10-40 Hz for blue whales)
    duration = 3.0  # 3 seconds
    sample_rate = 22050  # How many data points per second
    
    # Create time array
    time = np.linspace(0, duration, int(sample_rate * duration))
    
    # Simulate a simple whale call (low frequency sweep)
    frequency = 30  # 30 Hz - typical for whale calls
    whale_call = np.sin(2 * np.pi * frequency * time)
    
    print(f"Created a {duration} second simulated whale call")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Total data points: {len(whale_call)}")
    
    return time, whale_call, sample_rate

def visualize_whale_call(time, whale_call):
    """
    Show what our whale call looks like as a wave
    """
    plt.figure(figsize=(12, 6))
    
    # Plot the sound wave
    plt.subplot(2, 1, 1)
    plt.plot(time[:1000], whale_call[:1000])  # First 1000 points for clarity
    plt.title("Whale Call - Sound Wave")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    
    # Plot the frequency spectrum (this is what the AI will "see")
    plt.subplot(2, 1, 2)
    frequencies = np.fft.fftfreq(len(whale_call), 1/22050)
    spectrum = np.abs(np.fft.fft(whale_call))
    plt.plot(frequencies[:len(frequencies)//2], spectrum[:len(spectrum)//2])
    plt.title("Whale Call - Frequency Spectrum (What AI Sees)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.grid(True)
    plt.xlim(0, 100)  # Focus on low frequencies where whales sing
    
    plt.tight_layout()
    plt.show()

def create_realistic_whale_calls(duration=5.0, sample_rate=22050):
    """
    Create more realistic whale calls with different species characteristics
    """
    time = np.linspace(0, duration, int(sample_rate * duration))
    
    # 1. BLUE WHALE: Low frequency pulses (10-40 Hz)
    blue_whale_freq = 20  # Hz
    blue_whale_pulse = np.sin(2 * np.pi * blue_whale_freq * time)
    # Add harmonics (overtones that make it sound more natural)
    blue_whale_pulse += 0.3 * np.sin(2 * np.pi * blue_whale_freq * 2 * time)  # 2nd harmonic
    blue_whale_pulse += 0.1 * np.sin(2 * np.pi * blue_whale_freq * 3 * time)  # 3rd harmonic
    # Create pulse pattern (whales don't sing continuously)
    pulse_pattern = np.where((time % 1.0) < 0.4, 1, 0)  # 0.4s on, 0.6s off
    blue_whale_call = blue_whale_pulse * pulse_pattern
    
    # 2. HUMPBACK WHALE: Frequency sweeps (like songs)
    start_freq = 80  # Hz
    end_freq = 400   # Hz
    # Create a frequency sweep (frequency changes over time)
    sweep_freq = start_freq + (end_freq - start_freq) * (time / duration)
    humpback_call = np.sin(2 * np.pi * sweep_freq * time)
    # Add some warbling (frequency modulation)
    warble = 1 + 0.1 * np.sin(2 * np.pi * 5 * time)  # 5 Hz warble
    humpback_call = humpback_call * warble
    # Fade in/out to make it more natural
    fade = np.exp(-((time - duration/2) / (duration/4))**2)  # Gaussian envelope
    humpback_call = humpback_call * fade
    
    # 3. OCEAN BACKGROUND NOISE
    # Real ocean has random noise across many frequencies
    ocean_noise = np.random.normal(0, 0.1, len(time))  # White noise
    # Filter to emphasize low frequencies (like real ocean)
    b, a = signal.butter(3, 0.01, btype='low')  # Low-pass filter
    ocean_noise = signal.filtfilt(b, a, ocean_noise)
    
    # 4. WHALE CALL + NOISE (realistic scenario)
    # This is what our AI will need to detect!
    noisy_whale_call = blue_whale_call + 0.3 * ocean_noise
    
    return {
        'time': time,
        'blue_whale': blue_whale_call,
        'humpback': humpback_call,
        'ocean_noise': ocean_noise,
        'whale_with_noise': noisy_whale_call
    }

def visualize_realistic_calls(whale_data):
    """
    Show all our realistic whale calls
    """
    time = whale_data['time']
    
    plt.figure(figsize=(15, 12))
    
    # Show time-domain signals
    signals = ['blue_whale', 'humpback', 'ocean_noise', 'whale_with_noise']
    titles = ['Blue Whale (Low Freq Pulses)', 'Humpback (Frequency Sweep)', 
              'Ocean Background Noise', 'Blue Whale + Ocean Noise (Real Scenario)']
    
    for i, (signal_name, title) in enumerate(zip(signals, titles)):
        # Time domain plot
        plt.subplot(4, 2, i*2 + 1)
        sample_length = 44100  # Show 2 seconds worth
        plt.plot(time[:sample_length], whale_data[signal_name][:sample_length])
        plt.title(f"{title}")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Amplitude")
        plt.grid(True)
        
        # Frequency domain plot (what AI sees)
        plt.subplot(4, 2, i*2 + 2)
        frequencies = np.fft.fftfreq(len(whale_data[signal_name]), 1/22050)
        spectrum = np.abs(np.fft.fft(whale_data[signal_name]))
        plt.plot(frequencies[:len(frequencies)//2], spectrum[:len(spectrum)//2])
        plt.title(f"Frequency Spectrum")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Magnitude")
        plt.grid(True)
        plt.xlim(0, 500)  # Focus on whale frequency range
        
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Our original simple whale call
    print("=== SIMPLE WHALE CALL ===")
    time, whale_call, sr = explore_audio_basics()
    visualize_whale_call(time, whale_call)
    
    # Our new realistic whale calls
    print("\n=== REALISTIC WHALE CALLS ===")
    whale_data = create_realistic_whale_calls()
    visualize_realistic_calls(whale_data)