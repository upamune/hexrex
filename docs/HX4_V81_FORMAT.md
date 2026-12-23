# `HX4_V81` 4-Bit Quantization & `.hxr` Binary Container Specification

## 1. Design Rationale (Hexagon v81 HMX + HVX-128B + 8 MiB VTCM)

Qualcomm's Hexagon v81 HMX (32×32 systolic matrix engine, PRM `80-N2040-62 Rev. AA`) executes native `FP16` (`activation.hf` × `weight.hf`, 32×32×32 tiles) and `W8A8` (`activation.ub` × `weight.b`, 32×64×32 tiles), but **does not accept arbitrary 4-bit layouts directly from LPDDR**. Furthermore, transposing or scattering unpacked 4-bit weights inside VTCM (`vscatter`) causes severe VTCM bank conflicts and stalls the HMX pipeline.

`HX4_V81` solves this by **pre-permuting 4-bit weights offline in `hexrex-quant` to match the exact byte-pair interleaving of Hexagon v81's 2 KB HMX FP16 Weight Crouton (PRM Fig. 8)**, enabling zero-transpose HVX-128B decompression directly into VTCM double-buffers.

## 2. `hx4_v81_tile_t` Exact Memory Layout (576 Bytes = 4.50 bpw)

Any 2D linear weight matrix $W \in \mathbb{R}^{N \times K}$ (with $N \equiv 0 \pmod{32}$, $K \equiv 0 \pmod{32}$) is tiled into $(N/32) \times (K/32)$ tiles in **(n\_tile major, k\_tile minor)** order:

```
tile_index(n_tile, k_tile) = n_tile * (K / 32) + k_tile
```

This guarantees that accumulating across the full reduction dimension $K$ for a 32-output-channel stripe streams 100% contiguously through L2/DMA (`l2fetch`) into VTCM.

Each `hx4_v81_tile_t` covers 32 output channels (`n = 0..31`) × 32 input channels (`k = 0..31`) = 1,024 weights in **576 bytes** (64-byte cacheline aligned; 2 tiles = 1,152 bytes = 9 × 128B HVX vectors):

| Byte Offset | Size | Field | Layout |
| :--- | ---: | :--- | :--- |
| `0 .. 511` | 512 B (4 HVX vecs) | `qs[16][32]` | For `kp = 0..15`, `n = 0..31`: `qs[kp*32 + n] = (q_even & 0xF) \| ((q_odd & 0xF) << 4)` where `q_even` encodes $W[n, 2\cdot kp]$ and `q_odd` encodes $W[n, 2\cdot kp + 1]$ |
| `512 .. 575` | 64 B | `scales[32]` | IEEE-754 FP16 per-output-channel group-32 scale `s[n]` |

### Quantization & Dequantization Equations (Per-Channel Group-32 Full-Range Signed INT4)

For each output channel $n \in [0, 31]$ and input group $k \in [0, 31]$:

$$s_n^* = \arg\min_{s \in \{\alpha s_{\max}\},\ s' = \frac{\sum w q}{\sum q^2}} \sum_{k=0}^{31}\left(W[n,k] - \mathrm{fp16}(s') \cdot q_{n,k}\right)^2, \qquad q_{n,k} = \mathrm{clamp}\!\left(\mathrm{round}\!\left(\frac{W[n,k]}{s_n^*}\right) + 8,\ 0,\ 15\right)$$

$$\widehat{W}[n, k] = (q_{n,k} - 8) \cdot s_n^*$$

By default, `hexrex-quant` quantizes >95% of backbone linear weights (1.388B weights in LFM3-1.7B) to `HX4_V81` (4.50 bpw) with MSE-optimal scale clipping, while retaining norms, depthwise conv kernels, and 16-row attention gates in `FP32`, and keeping tied `embed_tokens`/`lm_head`, DFlash2 candidate codebooks, and the outlier-sensitive 4.4% projections (`self_attn.k_proj`, `self_attn.v_proj`, `conv.out_proj`) in `FP16` (achieving `Top-100 cos = 0.9960`, `KL = 0.00044 nats`, and 12/12 exact greedy token parity vs PyTorch FP32 in 1,395.7 MiB; optional `--quant-embed` packs to 930 MiB).

### Why Zero-Transpose Works on Hexagon v81 HVX + HMX

In PRM `80-N2040-62` Figure 8, HMX FP16 weight crouton vector `kp` (128 bytes = 64 FP16 values) expects:
- `vec[kp][2*n + 0] = W_fp16[k = 2*kp + 0, out_ch = n]`
- `vec[kp][2*n + 1] = W_fp16[k = 2*kp + 1, out_ch = n]`

In `hx4_v81_tile_t`, `qs[kp*32 + n]` stores `q(n, 2*kp)` in the low nibble and `q(n, 2*kp+1)` in the high nibble — **already in the exact `(2*n, 2*n+1)` output-channel order!** Expanding nibbles to FP16 and multiplying by duplicated `scales[n]` via `Q6_Vqf16_vmpy_VhfVhf` + `Q6_Vhf_equals_Vqf16` writes directly to `vtcm_wgt[kp]` with **zero transpose and zero `vscatter`**.

For `M = 1..2` token decode (memory-bandwidth bound), `hexrex_hvx_gemv_hx4_tile_qf32` keeps all 32 output channels parallel inside one 128-byte HVX `qf32` accumulator without materializing FP16 croutons at all.

## 3. `hx2_v81_tile_t` (384 Bytes = 3.00 bpw) for Extreme-Compression MoE Experts

For 30B+ MoE routed experts when targeting ultra-low RAM footprints, `hx2_v81_tile_t` packs 4 two-bit weights per byte (`qs[8][32] = 256 B`) + `scales[32]` (64 B FP16) + `mins[32]` (64 B FP16) = **384 bytes = exactly 3 HVX-128B vectors**.

## 4. `.hxr` v1 Container Format

- **Magic**: `0x31525848` (`"HXR1"`), little-endian.
- **Header (`hxr_header_t`)**: Fixed binary header carrying model hyperparameters (`arch`, `vocab_size`, `hidden_size`, `intermediate_size`, `num_layers`, `layer_types[64]`, `tap_layers[8]`, RoPE parameters, MoE/HC dimensions) — no JSON parsing on the runtime hot path.
- **Tensor Directory (`num_tensors * sizeof(hxr_tensor_desc_t)`)**: Name (`96 B`), `hxr_dtype_t`, `ndim`, `shape[4]`, 4096-byte aligned file `offset`, and `nbytes`.
- **Payload**: Every tensor payload begins on a **4,096-byte page boundary**, enabling zero-copy `mmap`, direct `pread` UFS 4.0 streaming (`MADV_RANDOM`), and DMA-BUF alignment without extra copies.
