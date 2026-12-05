# mypy: ignore-errors
"""ParaSpeechCLAP model definition (inference subset).

Vendored from https://github.com/ajd12342/paraspeechclap at 0393290
(``paraspeechclap/model.py``), which ships no package. Logging, debug hooks, the training
``forward`` and gradient checkpointing are removed; module names, parameter names and the
embedding computations are unchanged, so the released checkpoints load as-is.

MIT License

Copyright (c) 2026 Anuj Diwan

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class Projection(torch.nn.Module):
    def __init__(self, d_in: int, d_out: int, p: float = 0.5) -> None:
        super().__init__()
        self.linear1 = torch.nn.Linear(d_in, d_out, bias=False)
        self.linear2 = torch.nn.Linear(d_out, d_out, bias=False)
        self.layer_norm = torch.nn.LayerNorm(d_out)
        self.drop = torch.nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embed1 = self.linear1(x)
        embed2 = self.drop(self.linear2(F.gelu(embed1)))
        return self.layer_norm(embed1 + embed2)


class SpeechEncoder(torch.nn.Module):
    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.model_name = model_name
        self.is_wavlm = "wavlm" in model_name.lower()
        config = AutoConfig.from_pretrained(model_name)
        config.layerdrop = 0.0
        self.base = AutoModel.from_pretrained(model_name, config=config)
        self.hidden_size = self.base.config.hidden_size

    def forward(self, x, attention_mask=None):
        if self.is_wavlm:
            last_hidden_state = self.base(x, attention_mask=attention_mask, return_dict=False)[0]
        else:
            last_hidden_state = self.base(x, attention_mask=attention_mask).last_hidden_state
        if attention_mask is not None and hasattr(self.base, "_get_feature_vector_attention_mask"):
            mask = self.base._get_feature_vector_attention_mask(
                feature_vector_length=last_hidden_state.shape[1],
                attention_mask=attention_mask,
            ).unsqueeze(-1)
            mask = mask.to(dtype=last_hidden_state.dtype, device=last_hidden_state.device)
            return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return torch.mean(last_hidden_state, dim=1)


class TextEncoder(torch.nn.Module):
    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.base = AutoModel.from_pretrained(model_name)

    def forward(self, x):
        return self.base(**x).last_hidden_state[:, 0, :]


class CLAP(torch.nn.Module):
    def __init__(
        self,
        speech_name: str,
        text_name: str,
        embedding_dim: int = 768,
        projection_dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.audio_branch = SpeechEncoder(model_name=speech_name)
        self.text_branch = TextEncoder(model_name=text_name)
        self.audio_projection = Projection(
            self.audio_branch.hidden_size, embedding_dim, p=projection_dropout
        )
        self.text_projection = Projection(
            self.text_branch.base.config.hidden_size, embedding_dim, p=projection_dropout
        )
        self.log_logit_scale = torch.nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

    def get_audio_embedding(self, audio, attention_mask=None, normalize: bool = True):
        speech_emb = self.audio_projection(self.audio_branch(audio, attention_mask=attention_mask))
        return F.normalize(speech_emb, dim=-1) if normalize else speech_emb

    def get_text_embedding(self, text_input: dict, normalize: bool = True):
        text_emb = self.text_projection(self.text_branch(text_input))
        return F.normalize(text_emb, dim=-1) if normalize else text_emb
