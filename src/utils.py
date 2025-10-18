import pesq
import numpy as np
import torch
import matplotlib.pyplot as plt
import os

from IPython import display


def compute_pesq(clean_audio, denoised_audio, fs=16000, mode="wb"):
    """Вычисляет PESQ для батча (или одного аудио). Возвращает среднее."""
    pesq_scores = []
    for c, d in zip(clean_audio, denoised_audio):
        c = c.cpu().numpy().astype(np.float32)
        d = d.cpu().numpy().astype(np.float32)
        try:
            score = pesq.pesq(fs, c, d, mode)
            pesq_scores.append(score)
        except:
            pass
    return np.mean(pesq_scores)


def wav_to_mag_and_phase(
    wav, n_fft, hop_length, win_length, compress_factor=1.0, center=True
):
    hann_window = torch.hann_window(win_length).to(wav.device)
    stft_spec = torch.stft(
        wav,
        n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=hann_window,
        center=center,
        pad_mode="reflect",
        normalized=False,
        return_complex=True,
    )
    stft_spec = torch.view_as_real(stft_spec)

    mag = torch.sqrt(stft_spec.pow(2).sum(-1) + (1e-9))
    mag = torch.pow(mag, compress_factor)  # magnitude compression

    pha = torch.atan2(stft_spec[..., 1] + (1e-10), stft_spec[..., 0] + (1e-5))

    return mag, pha


def mag_and_phase_to_wav(
    mag, pha, n_fft, hop_length, win_length, compress_factor=1.0, center=True
):
    hann_window = torch.hann_window(win_length).to(mag.device)
    mag = torch.pow(mag, (1.0 / compress_factor))  # magnitude decompression

    com = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))

    wav = torch.istft(
        com,
        n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=hann_window,
        center=center,
    )

    return wav


def plot_metrics(train_losses, val_losses, val_pesqs):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training and Validation Loss")

    plt.subplot(1, 2, 2)
    plt.plot(val_pesqs, label="Val PESQ", color="green")
    plt.xlabel("Epoch")
    plt.ylabel("PESQ Score")
    plt.legend()
    plt.title("Validation PESQ")

    plt.tight_layout()
    plt.show()


def visualize_audio(wav):
    if wav.dim() == 2:
        wav = wav.mean(dim=0)

    plt.figure(figsize=(20, 5))
    plt.plot(wav, alpha=0.7, c="green")
    plt.grid()
    plt.xlabel("Time", size=20)
    plt.ylabel("Amplitude", size=20)
    plt.show()


def print_audio(audio, rate, name=None, visualize=False):
    if name:
        print(f"Audio {name}")
    display.display(display.Audio(audio, rate=rate, normalize=True))
    if visualize:
        visualize_audio(audio)


def denoise_one(
    val_dataset, model, device, params, sampling_rate, idx=None, visualize=False
):
    idx = idx or np.random.randint(0, len(val_dataset))
    with torch.no_grad():
        clean_audio, noisy_audio = val_dataset[idx]
        noisy_mag, noisy_phase = wav_to_mag_and_phase(noisy_audio, **params)
        pred_mag, pred_phase = model(
            noisy_mag.unsqueeze(0).to(device), noisy_phase.unsqueeze(0).to(device)
        )
        denoised_audio = mag_and_phase_to_wav(
            pred_mag.squeeze(0), pred_phase.squeeze(0), **params
        ).cpu()
        print_audio(noisy_audio, name="noisy", rate=sampling_rate, visualize=visualize)
        print_audio(
            denoised_audio, name="denoised", rate=sampling_rate, visualize=visualize
        )
        print_audio(clean_audio, name="clean", rate=sampling_rate, visualize=visualize)

def load_model(model, device, checkpoint_path=None):
    if not os.path.exists:
        raise FileNotFoundError("no given path exist")
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

