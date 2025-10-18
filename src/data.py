import os
import librosa
import torch
from torch.utils.data import Dataset
import random


class AudioDataset(Dataset):
    def __init__(
        self,
        training_indexes,
        clean_wavs_dir,
        noisy_wavs_dir,
        segment_size,
        sampling_rate,
        split=True,
        shuffle=True,
        n_cache_reuse=1,
        device=None,
    ):
        self.audio_indexes = training_indexes
        random.seed(1234)
        if shuffle:
            random.shuffle(self.audio_indexes)
        self.clean_wavs_dir = clean_wavs_dir
        self.noisy_wavs_dir = noisy_wavs_dir
        self.segment_size = segment_size
        self.sampling_rate = sampling_rate
        self.split = split
        self.cached_clean_wav = None
        self.cached_noisy_wav = None
        self.n_cache_reuse = n_cache_reuse
        self._cache_ref_count = 0
        self.device = device

    def __getitem__(self, index):
        filename = self.audio_indexes[index]
        if self._cache_ref_count == 0:
            clean_audio, _ = librosa.load(
                os.path.join(self.clean_wavs_dir, filename + ".wav"),
                sr=self.sampling_rate,
            )
            noisy_audio, _ = librosa.load(
                os.path.join(self.noisy_wavs_dir, filename + ".wav"),
                sr=self.sampling_rate,
            )
            length = min(len(clean_audio), len(noisy_audio))
            clean_audio, noisy_audio = clean_audio[:length], noisy_audio[:length]
            self.cached_clean_wav = clean_audio
            self.cached_noisy_wav = noisy_audio
            self._cache_ref_count = self.n_cache_reuse
        else:
            clean_audio = self.cached_clean_wav
            noisy_audio = self.cached_noisy_wav
            self._cache_ref_count -= 1

        clean_audio, noisy_audio = torch.FloatTensor(clean_audio), torch.FloatTensor(
            noisy_audio
        )
        norm_factor = torch.sqrt(len(noisy_audio) / torch.sum(noisy_audio**2.0))
        clean_audio = (clean_audio * norm_factor).unsqueeze(0)
        noisy_audio = (noisy_audio * norm_factor).unsqueeze(0)

        assert clean_audio.size(1) == noisy_audio.size(1)

        if self.split:
            if clean_audio.size(1) >= self.segment_size:
                max_audio_start = clean_audio.size(1) - self.segment_size
                audio_start = random.randint(0, max_audio_start)
                clean_audio = clean_audio[
                    :, audio_start : audio_start + self.segment_size
                ]
                noisy_audio = noisy_audio[
                    :, audio_start : audio_start + self.segment_size
                ]
            else:
                clean_audio = torch.nn.functional.pad(
                    clean_audio,
                    (0, self.segment_size - clean_audio.size(1)),
                    "constant",
                )
                noisy_audio = torch.nn.functional.pad(
                    noisy_audio,
                    (0, self.segment_size - noisy_audio.size(1)),
                    "constant",
                )

        return (clean_audio.squeeze(), noisy_audio.squeeze())

    def __len__(self):
        return len(self.audio_indexes)
