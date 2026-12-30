from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass
class Audio:
    signal: torch.Tensor
    lengths: torch.Tensor
    texts: list[str]
    languages: list[str]

    @classmethod
    def batch(cls, samples, device):
        waves, texts, languages = zip(*samples)
        waves = [torch.as_tensor(w, dtype=torch.float32) for w in waves]
        if any(not len(w) for w in waves) or any(not t.strip() for t in texts):
            raise ValueError("音频和参考文本不能为空")
        return cls(pad_sequence(waves, batch_first=True).to(device),
                   torch.tensor(list(map(len, waves)), device=device),
                   [t.strip() for t in texts], list(languages))
