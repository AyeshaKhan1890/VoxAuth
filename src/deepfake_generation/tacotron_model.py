"""Pure-PyTorch Coqui-compatible Tacotron 2 + HiFi-GAN inference for Urdu TTS."""
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

# Fallback map for Arabic-script codepoints absent from the Urdu Tacotron vocab.
_CHAR_FALLBACKS = {
    "\u064a": "\u06cc",  # Arabic Yeh -> Farsi/Urdu Yeh
    "\u0649": "\u06cc",  # Alef Maksura -> Urdu Yeh
    "\u0643": "\u06a9",  # Arabic Kaf -> Keheh
    "\u0629": "\u06c3",  # Teh Marbuta -> Teh Marbuta Goal
    "\u06be": "\u06be",
    "\u200c": "",        # ZWNJ not in Tacotron vocab
    "\u200d": "",        # ZWJ not in Tacotron vocab
}


class _Linear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.linear_layer = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer(x)


class _ConvBNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, activation: str | None):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.convolution1d = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad)
        self.batch_normalization = nn.BatchNorm1d(out_ch)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.batch_normalization(self.convolution1d(x))
        if self.activation == "relu":
            return F.relu(x)
        if self.activation == "tanh":
            return torch.tanh(x)
        return x


class _Encoder(nn.Module):
    def __init__(self, dim: int = 512):
        super().__init__()
        self.convolutions = nn.ModuleList([_ConvBNBlock(dim, dim, 5, "relu") for _ in range(3)])
        self.lstm = nn.LSTM(dim, dim // 2, num_layers=1, batch_first=True, bidirectional=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        for conv in self.convolutions:
            x = conv(x)
        x = x.transpose(1, 2)
        out, _ = self.lstm(x)
        return out


class _Prenet(nn.Module):
    def __init__(self, in_dim: int = 80, hidden_dim: int = 256, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.linear_layers = nn.ModuleList([
            _Linear(in_dim, hidden_dim, bias=False),
            _Linear(hidden_dim, hidden_dim, bias=False),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Tacotron 2 requires prenet dropout to remain active at inference time.
        for layer in self.linear_layers:
            x = F.dropout(F.relu(layer(x)), p=self.dropout, training=True)
        return x


class _LocationLayer(nn.Module):
    def __init__(self, attention_dim: int = 128, n_filters: int = 32, kernel_size: int = 31):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.location_conv1d = nn.Conv1d(2, n_filters, kernel_size=kernel_size, padding=pad, bias=False)
        self.location_dense = _Linear(n_filters, attention_dim, bias=False)

    def forward(self, attn_cat: torch.Tensor) -> torch.Tensor:
        return self.location_dense(self.location_conv1d(attn_cat).transpose(1, 2))


class _Attention(nn.Module):
    def __init__(self, query_dim: int = 1024, enc_dim: int = 512, attn_dim: int = 128):
        super().__init__()
        self.query_layer = _Linear(query_dim, attn_dim, bias=False)
        self.inputs_layer = _Linear(enc_dim, attn_dim, bias=False)
        self.v = _Linear(attn_dim, 1, bias=True)
        self.location_layer = _LocationLayer(attn_dim)

    def forward(
        self,
        query: torch.Tensor,
        inputs: torch.Tensor,
        processed_inputs: torch.Tensor,
        attn_cat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.query_layer(query.unsqueeze(1))
        loc = self.location_layer(attn_cat)
        energies = self.v(torch.tanh(q + processed_inputs + loc)).squeeze(-1)
        weights = F.softmax(energies, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), inputs).squeeze(1)
        return context, weights


class _Decoder(nn.Module):
    def __init__(self, enc_dim: int = 512, out_dim: int = 80):
        super().__init__()
        self.out_dim = out_dim
        self.prenet = _Prenet(out_dim, 256)
        self.attention_rnn = nn.LSTMCell(256 + enc_dim, 1024)
        self.attention = _Attention(1024, enc_dim, 128)
        self.decoder_rnn = nn.LSTMCell(1024 + enc_dim, 1024)
        self.linear_projection = _Linear(1024 + enc_dim, out_dim, bias=True)
        self.stopnet = nn.Sequential(nn.Dropout(0.1), _Linear(1024 + out_dim, 1, bias=True))

    @torch.inference_mode()
    def inference(
        self,
        memory: torch.Tensor,
        max_steps: int = 1500,
        stop_threshold: float = 0.5,
    ) -> torch.Tensor:
        bsz, t_enc, enc_dim = memory.shape
        device, dtype = memory.device, memory.dtype

        attn_h = torch.zeros(bsz, 1024, device=device, dtype=dtype)
        attn_c = torch.zeros(bsz, 1024, device=device, dtype=dtype)
        dec_h = torch.zeros(bsz, 1024, device=device, dtype=dtype)
        dec_c = torch.zeros(bsz, 1024, device=device, dtype=dtype)

        attn_w = torch.zeros(bsz, t_enc, device=device, dtype=dtype)
        attn_w_cum = torch.zeros(bsz, t_enc, device=device, dtype=dtype)
        attn_ctx = torch.zeros(bsz, enc_dim, device=device, dtype=dtype)

        dec_in = torch.zeros(bsz, self.out_dim, device=device, dtype=dtype)
        processed_memory = self.attention.inputs_layer(memory)

        mels = []
        for _ in range(max_steps):
            prenet_out = self.prenet(dec_in)
            attn_h, attn_c = self.attention_rnn(
                torch.cat([prenet_out, attn_ctx], dim=-1), (attn_h, attn_c)
            )
            attn_cat = torch.cat([attn_w.unsqueeze(1), attn_w_cum.unsqueeze(1)], dim=1)
            attn_ctx, attn_w = self.attention(attn_h, memory, processed_memory, attn_cat)
            attn_w_cum = attn_w_cum + attn_w

            dec_h, dec_c = self.decoder_rnn(
                torch.cat([attn_h, attn_ctx], dim=-1), (dec_h, dec_c)
            )
            dec_out = self.linear_projection(torch.cat([dec_h, attn_ctx], dim=-1))
            stop_logit = self.stopnet(torch.cat([dec_h, dec_out], dim=-1))

            mels.append(dec_out)
            if torch.sigmoid(stop_logit).item() > stop_threshold and len(mels) > 5:
                break
            dec_in = dec_out

        return torch.stack(mels, dim=2)


class _Postnet(nn.Module):
    def __init__(self, out_dim: int = 80, hidden_dim: int = 512):
        super().__init__()
        self.convolutions = nn.ModuleList([
            _ConvBNBlock(out_dim, hidden_dim, 5, "tanh"),
            _ConvBNBlock(hidden_dim, hidden_dim, 5, "tanh"),
            _ConvBNBlock(hidden_dim, hidden_dim, 5, "tanh"),
            _ConvBNBlock(hidden_dim, hidden_dim, 5, "tanh"),
            _ConvBNBlock(hidden_dim, out_dim, 5, None),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.convolutions:
            x = conv(x)
        return x


class Tacotron2(nn.Module):
    """Coqui TTS compatible Tacotron 2 acoustic model."""

    def __init__(self, num_chars: int = 182, out_channels: int = 80):
        super().__init__()
        self.embedding = nn.Embedding(num_chars, 512)
        self.encoder = _Encoder(512)
        self.decoder = _Decoder(512, out_channels)
        self.postnet = _Postnet(out_channels, 512)

    @torch.inference_mode()
    def inference(self, text_ids: torch.Tensor, max_steps: int = 1500) -> torch.Tensor:
        memory = self.encoder(self.embedding(text_ids))
        mel = self.decoder.inference(memory, max_steps=max_steps)
        return mel + self.postnet(mel)


class _ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilations: tuple[int, ...] = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(
                nn.Conv1d(channels, channels, kernel_size, dilation=d, padding=(kernel_size * d - d) // 2)
            )
            for d in dilations
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(
                nn.Conv1d(channels, channels, kernel_size, dilation=1, padding=(kernel_size - 1) // 2)
            )
            for _ in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = c1(F.leaky_relu(x, 0.1))
            xt = c2(F.leaky_relu(xt, 0.1))
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for layer in self.convs1:
            remove_weight_norm(layer)
        for layer in self.convs2:
            remove_weight_norm(layer)


class HifiganGenerator(nn.Module):
    """Coqui TTS compatible HiFi-GAN v2 vocoder generator."""

    def __init__(self, in_channels: int = 80, upsample_initial_channel: int = 128):
        super().__init__()
        self.num_kernels = 3
        self.conv_pre = weight_norm(nn.Conv1d(in_channels, upsample_initial_channel, 7, 1, padding=3))
        upsample_rates = (8, 8, 2, 2)
        upsample_kernels = (16, 16, 4, 4)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for u, k in zip(upsample_rates, upsample_kernels):
            self.ups.append(weight_norm(nn.ConvTranspose1d(ch, ch // 2, k, u, padding=(k - u) // 2)))
            ch //= 2
            for rk in (3, 7, 11):
                self.resblocks.append(_ResBlock1(ch, rk, (1, 3, 5)))
        self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, 0.1))
            xs = None
            for j in range(self.num_kernels):
                rb = self.resblocks[i * self.num_kernels + j]
                xs = rb(x) if xs is None else xs + rb(x)
            x = xs / self.num_kernels
        x = self.conv_post(F.leaky_relu(x))
        return torch.tanh(x)

    def remove_weight_norm(self) -> None:
        remove_weight_norm(self.conv_pre)
        for layer in self.ups:
            remove_weight_norm(layer)
        for rb in self.resblocks:
            rb.remove_weight_norm()
        remove_weight_norm(self.conv_post)


class TacotronUrduModel:
    """Loads fine-tuned Tacotron 2 + HiFi-GAN checkpoints and synthesizes Urdu audio."""

    def __init__(self, tacotron_ckpt: str | Path, vocoder_ckpt: str | Path):
        ckpt = torch.load(str(tacotron_ckpt), map_location="cpu", weights_only=False)
        config = ckpt["config"]
        chars = config["characters"]["characters"]
        self.char_to_id = {ch: idx for idx, ch in enumerate(chars)}
        self.sample_rate = int(config["audio"]["sample_rate"])
        out_channels = int(config.get("out_channels", 80))

        self.acoustic = Tacotron2(num_chars=len(chars), out_channels=out_channels)
        self.acoustic.load_state_dict(ckpt["model"], strict=True)
        self.acoustic.eval()

        voc_ckpt = torch.load(str(vocoder_ckpt), map_location="cpu", weights_only=False)
        voc_state = voc_ckpt["model"]
        init_ch = int(voc_state["conv_pre.bias"].shape[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.vocoder = HifiganGenerator(in_channels=out_channels, upsample_initial_channel=init_ch)
        self.vocoder.load_state_dict(voc_state, strict=True)
        self.vocoder.remove_weight_norm()
        self.vocoder.eval()

    def encode_text(self, text: str) -> list[int]:
        """Map Urdu text characters to Tacotron token IDs."""
        ids = []
        for ch in text:
            if ch in self.char_to_id:
                ids.append(self.char_to_id[ch])
                continue
            mapped = _CHAR_FALLBACKS.get(ch, "")
            for mch in mapped:
                if mch in self.char_to_id:
                    ids.append(self.char_to_id[mch])
        if not ids:
            raise ValueError("None of these characters are supported by the voice model.")
        return ids

    @torch.inference_mode()
    def synthesize(self, text: str) -> np.ndarray:
        """Synthesize a float32 waveform in [-1.0, 1.0] from cleaned Urdu text."""
        ids = self.encode_text(text)
        tokens = torch.tensor([ids], dtype=torch.long)
        max_steps = min(1500, max(250, len(ids) * 25))
        mel = self.acoustic.inference(tokens, max_steps=max_steps)
        wav = self.vocoder(mel)[0, 0].cpu().numpy()
        return np.clip(wav.astype("float32"), -1.0, 1.0)
