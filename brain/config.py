from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BrainConfig:
    # ── Tokenless UTF-8 Byte Architecture (Wernicke -> Hopfield Cortex -> Broca) ──
    language_model_id: str = "Wernicke-Hopfield-Broca-UTF8"
    architecture_label: str = "Bajty UTF-8 · Modern Hopfield · SDR k-WTA"

    # Raw UTF-8 bytes (0..255) + 4 control bytes (<PAD>=256, <BOS>=257, <EOS>=258, <MASK>=259)
    byte_vocab_size: int = 260
    patch_size: int = 4
    patch_stride: int = 4
    byte_embed_dim: int = 64
    max_input_bytes: int = 4096

    # VRAM budget in decimal GB, including reserved CUDA overhead.
    max_vram_gb: float = 14.0
    # Host RAM ceilings in decimal GB (process RSS + pinned, and the pinned share alone).
    max_ram_gb: float = 16.0
    max_pinned_ram_gb: float = 10.5
    use_bf16_weights: bool = True
    use_8bit_optimizer: bool = True
    living_brain_budget_mb: float = 512.0
    # Optional (L1, L2, PFC) population sizes for the cortical clock; None keeps defaults.
    living_cortical_sizes: tuple[int, int, int] | None = None
    # Biological cortical dynamics (two-compartment AdLIF + STP + 80/20 Dale's Law)
    living_use_adlif: bool = True
    living_use_dale_projections: bool = True
    # Biological developmental stage & NeuroScale-5080 scaling profile
    bio_strict_mode: bool = True
    brain_age_stage: str = "5y"  # "2y" | "5y" | "8y" | "12y"
    neuroscale_profile: str = "COMPACT"  # "COMPACT" | "STANDARD_5080" | "MAX_5080_16G"
    auditory_feedback_enabled: bool = True
    # NeuroScale-5080 opt-in active-path pillars (Pillar 3 NVFP4 Int4 synapses & Pillar 6 ErrorGatedClock)
    use_error_gated_clock: bool = False
    use_int4_synapses: bool = False

    # Shared Cortical Columns S, Z* in R^{16 x D} + Sequential Patch Columns [B, P_active, D]
    num_columns: int = 16
    column_dim: int = 1024
    wernicke_layers: int = 8
    wernicke_heads: int = 16
    wernicke_ff_dim: int = 2816
    wernicke_max_patch_slots: int = 96
    wernicke_rf_anchor_weight: float = 0.12

    # Biological Associative Cortex (Modern Continuous Hopfield + k-WTA SDR + Local Plasticity)
    bio_synapse_dtype: str = "fp8"  # Native Blackwell FP8 E4M3 per-row (fallback: int8 / bf16)
    num_neurons: int = 16384
    sdr_k: int = 656  # ~4.00% sparsity (within 3-5% biological k-WTA range)
    hopfield_beta: float = 12.0
    attractor_steps: int = 4  # 3-6 iterations
    cortex_rec_weight: float = 0.25
    cortex_pc_col_weight: float = 0.20
    cortex_hopfield_weight: float = 0.35
    pc_lr: float = 0.035
    hebb_lr: float = 0.018
    hebb_decay: float = 0.004
    homeostasis_lr: float = 0.02
    shy_downscale: float = 0.94
    shy_prune_eps: float = 0.008
    nrem_sleep_steps: int = 20
    nrem_replay_batch_size: int = 48
    rem_batch_size: int = 6
    rem_noise_std: float = 0.12
    engram_merge_threshold: float = 0.92

    # Broca Byte-Patching Transformer Decoder (Cross-Attention ONLY on Z*, head_dim=64 Tensor-Core optimal)
    broca_dim: int = 1024
    broca_layers: int = 12
    broca_heads: int = 16
    broca_ff_dim: int = 2816
    # Sparse Mixture-of-Experts (MoE) in Broca decoder FFN:
    # top_k=2 * 1408 = 2816 matches dense FFN active params; 8 experts -> 4x FFN capacity (1408 = 11*128 Tensor-Core optimal)
    broca_use_moe: bool = True
    broca_num_experts: int = 8
    broca_moe_top_k: int = 2
    broca_moe_expert_dim: int = 1408
    broca_moe_aux_loss_coef: float = 0.01
    broca_moe_z_loss_coef: float = 0.001
    # FFN architecture mode: "moe" (default SparseMoEFFN), "peer" (Product-Key Micro-Experts), or "dense" (SwiGLU)
    broca_ffn_mode: str = "moe"
    broca_vram_preset: str = "balanced"  # "balanced" | "compact_moe" | "low_vram_peer"
    peer_grid_size: int = 256
    peer_num_heads: int = 8
    peer_top_k: int = 8
    peer_cache_slots: int = 16384
    peer_lr: float = 3e-3
    peer_weight_decay: float = 1e-4
    peer_bank_quant: str = "int8"  # "int8" (C++ fast DMA) or "int4" (2x capacity in 10.5 GB Pinned RAM)
    broca_dropout: float = 0.2
    broca_max_seq_len: int = 1536
    broca_use_cuda_graphs: bool = True
    broca_lr: float = 4.0e-4
    broca_weight_decay: float = 0.05
    broca_label_smoothing: float = 0.05
    broca_dialogue_lr: float = 2.5e-4
    broca_dialogue_label_smoothing: float = 0.06
    broca_dialogue_early_stop_loss: float = 0.65
    broca_decoder_byte_dropout: float = 0.12
    broca_early_stop_loss: float = 0.90
    broca_z_noise_std: float = 0.03
    broca_z_dropout: float = 0.05
    broca_temperature: float = 0.55
    broca_top_p: float = 0.85
    broca_repetition_penalty: float = 1.12
    broca_max_new_bytes: int = 1024
    # Strictly OFF in biological mode: Broca reads ONLY cortical Z_ctx columns (never raw U:/A: or [Pamięć] text)
    broca_use_verbatim_prompt: bool = False
    broca_max_prompt_bytes: int = 512
    broca_verbatim_prompt_dropout: float = 0.15
    broca_verbatim_min_trained_steps: int = 10

    # Training epochs & GPU optimization (RTX 5080 / CUDA 12.8 — micro-batch + grad accum, zero OOM)
    language_bootstrap_epochs: int = 5
    language_train_epochs: int = 180
    cortex_sleep_epochs: int = 2
    broca_batch_size: int = 32
    broca_micro_batch_size: int = 16
    broca_grad_accum_steps: int = 2
    broca_pack_max_bytes: int = 576
    embed_batch_size: int = 24
    enable_torch_compile: bool = True
    broca_gradient_checkpointing: bool = True
    broca_checkpoint_every_n_layers: int = 2
    broca_use_sequence_packing: bool = True

    # Informational Sleep & Creativity (no artificial fatigue)
    max_energy: float = 100.0
    auto_sleep_pending_threshold: int = 24
    creativity_level: float = 0.80

    # Autonomous 2-hop Concept Graph (DMN idle thinking & REM bridge synthesis)
    dmn_enabled: bool = True
    dmn_always_think: bool = True
    idle_think_delay_sec: float = 15.0
    dmn_think_interval_sec: float = 12.0
    rem_2hop_steps: int = 5
    dmn_bridge_min_hop_sim: float = 0.32
    dmn_bridge_max_direct_sim: float = 0.25
    dmn_relaxed_min_hop_sim: float = 0.22
    dmn_relaxed_max_direct_sim: float = 0.45
    dmn_max_short_term_auto_sleep: int = 16

    # Memory Limits (Expanded Prefrontal Working Memory + Tensor Engram Banks on GPU)
    max_short_term_memories: int = 50000
    max_semantic_memories: int = 200000
    max_rem_reflections: int = 2000
    working_sdr_capacity: int = 64
    working_memory_slots: int = 8
    working_chat_window: int = 128
    working_chat_buffer: int = 256
    chat_log_limit: int = 2000
    self_critique_candidates: int = 3
    system2_reasoning_steps: int = 3
    self_correction_enabled: bool = True
    self_correction_threshold: float = 0.78

    # Recall top-k depths (tensor similarity)
    recall_top_hippo: int = 16
    recall_top_semantic: int = 24
    recall_top_rem: int = 8

    # Biological forgetting curve
    memory_decay_per_night: float = 0.96
    memory_prune_threshold: float = 0.18

    # Autonomous Web Study settings
    study_max_rounds: int = 4
    study_pages_per_round: int = 3
    study_target_mastery: float = 85.0
    study_http_timeout: int = 12
    study_fetch_workers: int = 3

    # Optional Teacher / Hybrid LLM (Default OFF in chat -> 100% self-sufficient brain; Bielik used on-demand as Teacher)
    use_local_llm_broca: bool = False
    teacher_model_id: str = "MassivDash/Bielik-4.5B-v3-heretic"
    broca_llm_model_id: str = "MassivDash/Bielik-4.5B-v3-heretic"
    broca_llm_fallback_model_id: str = "MassivDash/Bielik-4.5B-v3-heretic"
    broca_llm_max_new_tokens: int = 2048
    broca_llm_lora_r: int = 16
    broca_llm_lora_alpha: int = 32
    broca_llm_lora_lr: float = 1.5e-4
    broca_llm_sleep_epochs: int = 2

    # Persistence
    state_dir: str = "brain_state"

    @classmethod
    def from_vram_preset(cls, preset: str = "balanced", **overrides: object) -> "BrainConfig":
        """Build a VRAM-optimized BrainConfig preset keeping idle VRAM <= 3.0 GB."""
        p = str(preset or "balanced").strip().lower()
        base: dict[str, object] = {"broca_vram_preset": p}
        if p == "low_vram_peer":
            base.update(
                {
                    "broca_ffn_mode": "peer",
                    "broca_use_moe": False,
                    "peer_cache_slots": 8192,
                    "broca_micro_batch_size": 8,
                    "broca_grad_accum_steps": 3,
                }
            )
        elif p == "compact_moe":
            base.update(
                {
                    "broca_ffn_mode": "moe",
                    "broca_use_moe": True,
                    "broca_num_experts": 4,
                    "broca_moe_top_k": 2,
                    "broca_moe_expert_dim": 1408,
                    "broca_micro_batch_size": 8,
                    "broca_grad_accum_steps": 3,
                }
            )
        else:
            # "balanced": full 8-expert bf16 MoE (~1.04 GB VRAM, ~1.7-1.9 GB total idle VRAM <= 3.0 GB)
            base.update(
                {
                    "broca_ffn_mode": "moe",
                    "broca_use_moe": True,
                    "broca_micro_batch_size": 6,
                    "broca_grad_accum_steps": 4,
                    "broca_checkpoint_every_n_layers": 1,
                }
            )
        base.update(overrides)
        return cls(**base)
