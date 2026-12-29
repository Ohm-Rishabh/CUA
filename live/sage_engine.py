"""GPU-hosted Sage-Interaction real-time continuous audio-visual engine.

ONLY internlm/Sage-Interaction (MiniCPM-o architecture). Zero auxiliary models.
Uses CUDA Graphs for:
  1. GPU BGRA->RGB + FP16 SigLIP vision tower + Resampler (~2.5-3.5 ms on H100)
  2. GPU Whisper mel-STFT + audio encoder (~2.5 ms on H100)
  3. Zero-copy static prefix KV + Unpadded FlashAttention Qwen3 prefill (~10-13 ms)
  4. Unpadded FlashAttention Qwen3 autoregressive 1-token decode (~4.5-5.5 ms/tok)
"""
from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from transformers import StaticCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from gpu.vision import pack, prepare

MODEL_DIR = Path("models/sage-interaction")
SYSTEM_INSTRUCTION = (
    "You are watching a live macOS desktop screen. Briefly describe what is currently visible on "
    "the screen (active app, window title, and main content) in one short, factual sentence.\n"
)


def _mel_setup(mel: np.ndarray, device: str):
    freq = torch.arange(201, dtype=torch.float64)[:, None]
    t = torch.arange(400, dtype=torch.float64)[None, :]
    theta = 2 * torch.pi * freq * t / 400
    basis = (
        torch.cat((theta.cos(), theta.sin()), 0) * torch.hann_window(400, dtype=torch.float64)
    ).float().T.contiguous().to(device)
    filters = torch.as_tensor(mel, device=device, dtype=torch.float32)

    def run_mel(audio_i16: torch.Tensor) -> torch.Tensor:
        x = audio_i16.float().view(1, -1) / 32768.0
        frames = F.pad(x, (200, 200)).unfold(1, 400, 160)[:, :200]
        re, im = (frames @ basis).chunk(2, -1)
        energy = (re.square() + im.square()) @ filters
        log = energy.clamp_min(1e-10).log10()
        return ((torch.maximum(log, log.amax() - 8) + 4) * 0.25).transpose(1, 2).contiguous()

    return run_mel


def _flash_lengths(pos: torch.Tensor):
    width = len(pos)
    cq = torch.zeros(2, device=pos.device, dtype=torch.int32)
    ck = torch.zeros_like(cq)
    cq[1] = width
    ck[1] = pos[-1] + 1
    return cq, ck


def _flash_attn(q, k, v, cq, ck, scale):
    return torch.ops.aten._flash_attention_forward.default(
        q[0].transpose(0, 1),
        k[0].transpose(0, 1),
        v[0].transpose(0, 1),
        cq,
        ck,
        q.size(2),
        k.size(2),
        0.0,
        True,
        False,
        scale=scale,
    )[0][None]


class _CapturedGraph:
    def __init__(self, fn):
        self.fn = fn  # Retain closure and all captured buffers for graph lifetime.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                ref = fn()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.out = fn()
        self.graph.replay()
        torch.testing.assert_close(ref, self.out)

    def replay(self):
        self.graph.replay()
        return self.out


class SageLiveEngine:
    @torch.inference_mode()
    def __init__(
        self,
        width: int = 560,
        height: int = 364,
        max_gen: int = 16,
        model_dir: Path = MODEL_DIR,
    ):
        if width % 14 != 0 or height % 14 != 0:
            raise ValueError(f"Dimensions must be multiples of 14, got {width}x{height}")
        self.width = width
        self.height = height
        self.max_gen = max_gen
        self.device = torch.cuda.get_device_name()
        self.model_name = "internlm/Sage-Interaction"
        self.has_vision = False

        sys.path.insert(0, str(Path("sage").resolve()))
        import run as sage_run

        t0 = time.perf_counter()
        self.duplex = sage_run.load_model(model_dir)
        self.model = self.duplex.model
        self.llm = self.model.llm
        self.tok = self.duplex.tokenizer
        self.llm.config._attn_implementation = "sdpa"
        self.eos_ids = {self.tok.eos_token_id}
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tok.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                self.eos_ids.add(tid)

        # 1. Vision CUDA Graph: BGRA uint8 -> GPU RGB -> FP16 SigLIP + Resampler -> [64, 4096] BF16
        vis_weights = {
            k: v for k, v in self.model.state_dict().items() if k.startswith(("vpm.", "resampler."))
        }
        assert len(vis_weights) == 450, f"Expected 450 vision tensors, got {len(vis_weights)}"
        self._vision_fn = prepare(pack(vis_weights, "cuda", torch.float16), height, width)
        self.bgra_pinned = torch.empty((height, width, 4), dtype=torch.uint8, pin_memory=True)
        self.bgra_gpu = torch.zeros((height, width, 4), dtype=torch.uint8, device="cuda")
        # Seed with non-trivial pattern for A/B/A graph verification
        y, x = np.indices((height, width))
        seed = np.full((height, width, 4), 240, dtype=np.uint8)
        seed[:, :, 0] = (x * 3) % 256
        seed[:, :, 1] = (y * 5) % 256
        seed[:, :, 2] = ((x + y) * 2) % 256
        self.bgra_gpu.copy_(torch.from_numpy(seed))

        def run_vision():
            rgb = self.bgra_gpu[:, :, :3].flip(-1).contiguous()
            return self._vision_fn(rgb).bfloat16()

        self._vis_graph = _CapturedGraph(run_vision)
        # A/B/A verification that captured graph actually reads updated bgra_gpu
        orig = self._vis_graph.out.clone()
        self.bgra_gpu.copy_(self.bgra_gpu.flip(1))
        flipped = self._vis_graph.replay().clone()
        torch.testing.assert_close(flipped, run_vision())
        assert not torch.equal(orig, flipped), "Vision graph did not reflect input update"
        self.bgra_gpu.copy_(torch.from_numpy(seed))
        torch.testing.assert_close(self._vis_graph.replay(), orig)
        self.vis_embeds = self._vis_graph.out  # [64, 4096] BF16, updated in place by vis_graph

        # 2. Whisper Audio CUDA Graph: 2s 16 kHz int16 PCM -> [20, 4096] BF16
        self.audio_ring = np.zeros(32000, dtype=np.int16)
        self.audio_samples = 0
        self.audio_pinned = torch.zeros(32000, dtype=torch.int16, pin_memory=True)
        self.audio_gpu = torch.zeros(32000, dtype=torch.int16, device="cuda")
        self._mel_fn = _mel_setup(self.duplex.processor.audio_processor.mel_filters, "cuda")
        chunk = self.model.subsequent_chunk_mask(size=100, chunk_size=50, num_left_chunks=-1, device="cuda")
        self._aud_mask = torch.zeros(1, 1, 100, 100, device="cuda", dtype=torch.bfloat16).masked_fill_(
            ~chunk.bool(), float("-inf")
        )

        def run_audio():
            h = self.model.apm(
                self._mel_fn(self.audio_gpu),
                attention_mask=self._aud_mask,
                output_hidden_states=False,
                use_cache=False,
            ).last_hidden_state
            return self.model.audio_avg_pooler(
                self.model.audio_projection_layer(h).transpose(1, 2)
            ).transpose(1, 2)[0].bfloat16()

        self._aud_graph = _CapturedGraph(run_audio)
        self.aud_embeds = self._aud_graph.out  # [20, 4096] BF16

        # 3. Shared prompt prefix + StaticCache + Unpadded FlashAttention Qwen3 graphs
        img_tag = "<image_id>0</image_id><image>" + "<unk>" * 64 + "</image>"
        aud_tag = "<|audio_start|>" + "<unk>" * 20 + "<|audio_end|>"
        ids_vis = self.tok.apply_chat_template(
            [{"role": "user", "content": SYSTEM_INSTRUCTION + img_tag}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids_av = self.tok.apply_chat_template(
            [{"role": "user", "content": SYSTEM_INSTRUCTION + img_tag + "\n" + aud_tag}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        img_start = ids_vis.index(self.tok.convert_tokens_to_ids("<image>")) + 1
        assert ids_av[:img_start] == ids_vis[:img_start], "Shared prefix mismatch"
        aud_start = ids_av.index(self.tok.convert_tokens_to_ids("<|audio_start|>")) + 1
        unk_id = self.tok.convert_tokens_to_ids("<unk>")
        assert ids_vis[img_start : img_start + 64] == [unk_id] * 64
        assert ids_av[aud_start : aud_start + 20] == [unk_id] * 20

        prefix_ids = ids_vis[:img_start]
        suffix_vis_ids = ids_vis[img_start + 64 :]
        between_ids = ids_av[img_start + 64 : aud_start]
        suffix_av_ids = ids_av[aud_start + 20 :]

        embed = self.llm.get_input_embeddings()
        self.prefix_len = len(prefix_ids)
        self.vis_width = 64 + len(suffix_vis_ids)
        self.av_width = 64 + len(between_ids) + 20 + len(suffix_av_ids)
        self.capacity = self.prefix_len + max(self.vis_width, self.av_width) + max_gen + 32

        self._suffix_vis_emb = embed(torch.tensor(suffix_vis_ids, device="cuda")).detach()
        self._between_emb = embed(torch.tensor(between_ids, device="cuda")).detach()
        self._suffix_av_emb = embed(torch.tensor(suffix_av_ids, device="cuda")).detach()
        self._positions = torch.arange(self.capacity, device="cuda", dtype=torch.long)

        self.kv = StaticCache(
            self.llm.config,
            max_batch_size=1,
            max_cache_len=self.capacity,
            device=self.llm.device,
            dtype=self.llm.dtype,
        )
        # Prefill the immutable system prompt prefix ONCE into slots [0 : prefix_len]
        prefix_emb = embed(torch.tensor([prefix_ids], device="cuda"))
        self._llm_forward(prefix_emb, self._positions[: self.prefix_len])

        # Capture vision-only prefill graph at fixed [prefix_len : prefix_len + vis_width]
        self._pos_vis = self._positions[self.prefix_len : self.prefix_len + self.vis_width].clone()

        def run_prefill_vis():
            emb = torch.cat((self.vis_embeds, self._suffix_vis_emb), dim=0).unsqueeze(0)
            logits = self._llm_forward(emb, self._pos_vis)
            return logits[0, -1].argmax().view(1)

        self._prefill_vis_graph = _CapturedGraph(run_prefill_vis)

        # Capture vision+audio prefill graph at fixed [prefix_len : prefix_len + av_width]
        self._pos_av = self._positions[self.prefix_len : self.prefix_len + self.av_width].clone()

        def run_prefill_av():
            emb = torch.cat(
                (self.vis_embeds, self._between_emb, self.aud_embeds, self._suffix_av_emb), dim=0
            ).unsqueeze(0)
            logits = self._llm_forward(emb, self._pos_av)
            return logits[0, -1].argmax().view(1)

        self._prefill_av_graph = _CapturedGraph(run_prefill_av)

        # Capture 1-token autoregressive decode graph with dynamic GPU-resident position
        self._dec_tok = torch.zeros(1, dtype=torch.long, device="cuda")
        self._dec_pos = torch.tensor([self.prefix_len + self.vis_width], dtype=torch.long, device="cuda")

        def run_decode_step():
            emb = embed(self._dec_tok).unsqueeze(0)  # [1, 1, 4096]
            logits = self._llm_forward(emb, self._dec_pos)
            return logits[0, -1].argmax().view(1)

        self._decode_graph = _CapturedGraph(run_decode_step)

        # Verify decode graph against eager at an offset position
        self._prefill_vis_graph.replay()
        self._dec_tok.copy_(self._prefill_vis_graph.out)
        self._dec_pos.fill_(self.prefix_len + self.vis_width)
        tok_graph = self._decode_graph.replay().item()
        tok_eager = run_decode_step().item()
        assert tok_graph == tok_eager, f"Decode graph mismatch: {tok_graph} != {tok_eager}"
        torch.cuda.synchronize()
        print(
            f"SageLiveEngine ready on {self.device} ({width}x{height}) in {time.perf_counter()-t0:.2f}s "
            f"(prefix={self.prefix_len}, vis_w={self.vis_width}, av_w={self.av_width}, cap={self.capacity})",
            flush=True,
        )

    def _llm_forward(self, embeds: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        cq, ck = _flash_lengths(pos)

        def apply(module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, **kwargs):
            return _flash_attn(query, key, value, cq, ck, scaling), None

        with patch.dict(ALL_ATTENTION_FUNCTIONS, sdpa=apply):
            h = self.llm.model(
                inputs_embeds=embeds,
                position_ids=pos.unsqueeze(0),
                cache_position=pos,
                past_key_values=self.kv,
                use_cache=True,
                return_dict=True,
                output_hidden_states=False,
            ).last_hidden_state
            return self.llm.lm_head(h[:, -1:])

    @torch.inference_mode()
    def observe_bgra(self, bgra: np.ndarray) -> float:
        if bgra.shape != (self.height, self.width, 4):
            raise ValueError(f"Expected {(self.height, self.width, 4)}, got {bgra.shape}")
        t0 = time.perf_counter_ns()
        np.copyto(self.bgra_pinned.numpy(), bgra)
        self.bgra_gpu.copy_(self.bgra_pinned, non_blocking=True)
        self._vis_graph.replay()
        torch.cuda.synchronize()
        self.has_vision = True
        return (time.perf_counter_ns() - t0) / 1e6

    def push_audio(self, pcm_bytes: bytes) -> int:
        chunk = np.frombuffer(pcm_bytes, dtype="<i2")
        n = len(chunk)
        if n >= len(self.audio_ring):
            self.audio_ring[:] = chunk[-len(self.audio_ring) :]
        elif n > 0:
            self.audio_ring[:-n] = self.audio_ring[n:]
            self.audio_ring[-n:] = chunk
        self.audio_samples = min(len(self.audio_ring), self.audio_samples + n)
        return n

    @torch.inference_mode()
    def infer(self, max_tokens: int = 8, use_audio: bool = False, prompt: str = "") -> dict[str, Any]:
        if not self.has_vision:
            raise RuntimeError("No frame observed yet")
        max_tokens = max(1, min(int(max_tokens), self.max_gen))
        audio_ms = 0.0
        if use_audio:
            ta0 = time.perf_counter_ns()
            np.copyto(self.audio_pinned.numpy(), self.audio_ring)
            self.audio_gpu.copy_(self.audio_pinned, non_blocking=True)
            self._aud_graph.replay()
            torch.cuda.synchronize()
            audio_ms = (time.perf_counter_ns() - ta0) / 1e6

        t0 = time.perf_counter_ns()
        if use_audio:
            first_t = self._prefill_av_graph.replay()
            cur_pos = self.prefix_len + self.av_width
        else:
            first_t = self._prefill_vis_graph.replay()
            cur_pos = self.prefix_len + self.vis_width
        tok_id = int(first_t.item())
        ttft_ms = (time.perf_counter_ns() - t0) / 1e6

        generated = []
        if tok_id not in self.eos_ids:
            generated.append(tok_id)
            for _ in range(max_tokens - 1):
                self._dec_tok.fill_(tok_id)
                self._dec_pos.fill_(cur_pos)
                cur_pos += 1
                tok_id = int(self._decode_graph.replay().item())
                if tok_id in self.eos_ids:
                    break
                generated.append(tok_id)

        llm_ms = (time.perf_counter_ns() - t0) / 1e6
        text = self.tok.decode(generated, skip_special_tokens=True).strip()
        return {
            "text": text,
            "tokens_out": len(generated),
            "audio_ms": audio_ms,
            "ttft_ms": ttft_ms,
            "llm_ms": llm_ms,
        }
