//! TalkerModel for autoregressive semantic token generation
//!
//! The Talker model generates semantic tokens (group 1) from text input.
//! It uses:
//! - Text embedding (vocab_size=151936 → 2048)
//! - Text projection (2048 → 1024 via SwiGLU)
//! - 28 transformer decoder layers with KV caching
//! - Codec embedding for generated tokens (3072 → 1024)
//! - Codec head for predicting next semantic token (1024 → 3072)
//!
//! ## CustomVoice Support
//!
//! For CustomVoice models, the input format includes:
//! - ChatML text tokens: `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`
//! - Codec prefix: `[codec_think, think_bos, language, think_eos]`
//! - Speaker token embedding
//! - Codec BOS: `[codec_pad, codec_bos]`

use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::{embedding, linear_no_bias, rms_norm, Embedding, Linear, RmsNorm, VarBuilder};
use std::collections::HashMap;
use std::str::FromStr;

use super::config::Qwen3TTSConfig;
use super::kv_cache::{AnyKVCache, KVCache, PreAllocKVCache};
use super::transformer::{DecoderLayer, MRoPE, RoPEType, RotaryEmbedding};
use candle_core::DType as CDType;

/// ChatML special token IDs
pub mod special_tokens {
    pub const IM_START: u32 = 151644;
    pub const IM_END: u32 = 151645;
    pub const ASSISTANT: u32 = 77091;
    pub const NEWLINE: u32 = 198;
}

/// TTS special token IDs (text vocabulary tokens for TTS generation)
pub mod tts_tokens {
    pub const TTS_PAD: u32 = 151671;
    pub const TTS_BOS: u32 = 151672;
    pub const TTS_EOS: u32 = 151673;
}

/// Codec special token IDs
pub mod codec_tokens {
    pub const CODEC_PAD: u32 = 2148;
    pub const CODEC_BOS: u32 = 2149;
    pub const CODEC_EOS: u32 = 2150;
    pub const CODEC_THINK: u32 = 2154;
    pub const CODEC_NOTHINK: u32 = 2155;
    pub const CODEC_THINK_BOS: u32 = 2156;
    pub const CODEC_THINK_EOS: u32 = 2157;
    /// Total codec vocabulary size (semantic + acoustic + control tokens)
    pub const CODEC_VOCAB_SIZE: usize = 3072;
}

/// Language IDs for codec prefix
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Chinese,
    English,
    Japanese,
    Korean,
    German,
    French,
    Russian,
    Portuguese,
    Spanish,
    Italian,
}

impl FromStr for Language {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "english" | "en" => Ok(Language::English),
            "chinese" | "zh" => Ok(Language::Chinese),
            "japanese" | "ja" => Ok(Language::Japanese),
            "korean" | "ko" => Ok(Language::Korean),
            "german" | "de" => Ok(Language::German),
            "french" | "fr" => Ok(Language::French),
            "russian" | "ru" => Ok(Language::Russian),
            "portuguese" | "pt" => Ok(Language::Portuguese),
            "spanish" | "es" => Ok(Language::Spanish),
            "italian" | "it" => Ok(Language::Italian),
            _ => anyhow::bail!("Unknown language: {}", s),
        }
    }
}

impl Language {
    /// Get the codec language token ID
    pub fn token_id(&self) -> u32 {
        match self {
            Language::Chinese => 2055,
            Language::English => 2050,
            Language::Japanese => 2058,
            Language::Korean => 2064,
            Language::German => 2053,
            Language::French => 2061,
            Language::Russian => 2069,
            Language::Portuguese => 2071,
            Language::Spanish => 2054,
            Language::Italian => 2070,
        }
    }
}

/// Speaker IDs for CustomVoice model
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Speaker {
    Serena,
    Vivian,
    UncleFu,
    Ryan,
    Aiden,
    OnoAnna,
    Sohee,
    Eric,
    Dylan,
}

impl FromStr for Speaker {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "ryan" => Ok(Speaker::Ryan),
            "serena" => Ok(Speaker::Serena),
            "vivian" => Ok(Speaker::Vivian),
            "aiden" => Ok(Speaker::Aiden),
            "uncle_fu" | "unclefu" => Ok(Speaker::UncleFu),
            "ono_anna" | "onoanna" => Ok(Speaker::OnoAnna),
            "sohee" => Ok(Speaker::Sohee),
            "eric" => Ok(Speaker::Eric),
            "dylan" => Ok(Speaker::Dylan),
            _ => anyhow::bail!("Unknown speaker: {}", s),
        }
    }
}

impl Speaker {
    /// Get the speaker token ID
    pub fn token_id(&self) -> u32 {
        match self {
            Speaker::Serena => 3066,
            Speaker::Vivian => 3065,
            Speaker::UncleFu => 3010,
            Speaker::Ryan => 3061,
            Speaker::Aiden => 2861,
            Speaker::OnoAnna => 2873,
            Speaker::Sohee => 2864,
            Speaker::Eric => 2875,
            Speaker::Dylan => 2878,
        }
    }

    /// Get the native language for this speaker
    pub fn native_language(&self) -> Language {
        match self {
            Speaker::Serena
            | Speaker::Vivian
            | Speaker::UncleFu
            | Speaker::Eric
            | Speaker::Dylan => Language::Chinese,
            Speaker::Ryan | Speaker::Aiden => Language::English,
            Speaker::OnoAnna => Language::Japanese,
            Speaker::Sohee => Language::Korean,
        }
    }
}

/// Talker model configuration
#[derive(Debug, Clone)]
pub struct TalkerConfig {
    /// Text vocabulary size (151936)
    pub text_vocab_size: usize,
    /// Text embedding dimension (2048)
    pub text_embed_dim: usize,
    /// Hidden dimension (1024)
    pub hidden_size: usize,
    /// Intermediate size for text projection (2048)
    pub text_proj_intermediate: usize,
    /// Intermediate size for MLP (3072)
    pub intermediate_size: usize,
    /// Number of transformer layers (28)
    pub num_hidden_layers: usize,
    /// Number of attention heads (16)
    pub num_attention_heads: usize,
    /// Number of KV heads for GQA (8)
    pub num_key_value_heads: usize,
    /// Head dimension (128)
    pub head_dim: usize,
    /// RMS norm epsilon
    pub rms_norm_eps: f64,
    /// RoPE theta
    pub rope_theta: f64,
    /// Max position embeddings
    pub max_position_embeddings: usize,
    /// Codec vocabulary size (3072 - includes special tokens)
    pub codec_vocab_size: usize,
    /// MRoPE section for multimodal rotary embedding [T, H, W]
    /// None = use standard RoPE, Some([24, 20, 20]) = use interleaved MRoPE
    pub mrope_section: Option<[usize; 3]>,
}

impl Default for TalkerConfig {
    /// Default config for 0.6B models (hidden=1024).
    ///
    /// All model variants use MRoPE with section `[24, 20, 20]`.
    fn default() -> Self {
        Self {
            text_vocab_size: 151936,
            text_embed_dim: 2048,
            hidden_size: 1024,
            text_proj_intermediate: 2048,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1000000.0,
            max_position_embeddings: 32768,
            codec_vocab_size: 3072,
            mrope_section: Some([24, 20, 20]),
        }
    }
}

impl TalkerConfig {
    /// Create config from parsed HuggingFace config.json.
    ///
    /// This is the preferred constructor — it reads all dimensions from the
    /// model's config.json rather than hardcoding them.
    pub fn from_parsed(parsed: &super::config::ParsedModelConfig) -> Self {
        Self {
            text_vocab_size: parsed.talker_text_vocab_size,
            text_embed_dim: parsed.talker_text_hidden_size,
            hidden_size: parsed.talker_hidden_size,
            text_proj_intermediate: parsed.talker_text_hidden_size,
            intermediate_size: parsed.talker_intermediate_size,
            num_hidden_layers: parsed.talker_num_hidden_layers,
            num_attention_heads: parsed.talker_num_attention_heads,
            num_key_value_heads: parsed.talker_num_key_value_heads,
            head_dim: parsed.talker_head_dim,
            rms_norm_eps: parsed.talker_rms_norm_eps,
            rope_theta: parsed.talker_rope_theta,
            max_position_embeddings: parsed.talker_max_position_embeddings,
            codec_vocab_size: parsed.talker_vocab_size,
            mrope_section: parsed.mrope_section,
        }
    }

    /// Create config for 1.7B models (larger hidden dimension, MRoPE)
    pub fn custom_voice() -> Self {
        Self {
            text_vocab_size: 151936,
            text_embed_dim: 2048,
            hidden_size: 2048,
            text_proj_intermediate: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1000000.0,
            max_position_embeddings: 32768,
            codec_vocab_size: 3072,
            mrope_section: Some([24, 20, 20]),
        }
    }

    /// Convert to a Qwen3TTSConfig for building DecoderLayers
    pub fn to_layer_config(&self) -> Qwen3TTSConfig {
        Qwen3TTSConfig {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: Some(self.num_key_value_heads),
            head_dim_override: Some(self.head_dim),
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            ..Default::default()
        }
    }
}

/// Text projection with SwiGLU activation
/// Maps text embeddings (2048) to hidden dimension (1024)
pub struct TextProjection {
    fc1: Linear,
    fc2: Linear,
}

impl TextProjection {
    /// Create from VarBuilder with config dimensions
    pub fn new(config: &TalkerConfig, vb: VarBuilder) -> Result<Self> {
        let fc1 = candle_nn::linear(
            config.text_embed_dim,
            config.text_proj_intermediate,
            vb.pp("linear_fc1"),
        )?;
        let fc2 = candle_nn::linear(
            config.text_proj_intermediate,
            config.hidden_size,
            vb.pp("linear_fc2"),
        )?;
        Ok(Self { fc1, fc2 })
    }

    /// Forward pass: fc1 -> silu -> fc2
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let hidden = self.fc1.forward(x)?;
        let hidden = candle_nn::ops::silu(&hidden)?;
        Ok(self.fc2.forward(&hidden)?)
    }
}

/// TalkerModel for autoregressive semantic token generation
pub struct TalkerModel {
    /// Text embedding [text_vocab_size, text_embed_dim]
    text_embedding: Embedding,
    /// Text projection (2048 -> 1024)
    text_projection: TextProjection,
    /// Codec embedding [codec_vocab_size, hidden_size]
    codec_embedding: Embedding,
    /// Transformer decoder layers
    layers: Vec<DecoderLayer>,
    /// Final RMS norm
    norm: RmsNorm,
    /// Codec head (hidden_size -> codec_vocab_size)
    codec_head: Linear,
    /// Rotary position embedding (standard or MRoPE)
    rope: RoPEType,
    /// Optional RoPE copy on GPU when layers are sharded to GPU
    rope_gpu: Option<RoPEType>,
    /// Configuration
    config: TalkerConfig,
    /// Device
    device: Device,
    /// Device for input shard
    input_device: Device,
    /// Per-layer device mapping (length == num_hidden_layers)
    layer_devices: Vec<Device>,
}

impl TalkerModel {
    /// Load model from weight tensors with auto-detected config
    ///
    /// Inspects `talker.model.norm.weight` shape to determine model variant:
    /// - hidden_size=1024 → Base model (`TalkerConfig::default()`)
    /// - hidden_size=2048 → CustomVoice model (`TalkerConfig::custom_voice()`)
    pub fn from_weights(weights: &HashMap<String, Tensor>, device: &Device) -> Result<Self> {
        let norm_weight = weights
            .get("talker.model.norm.weight")
            .ok_or_else(|| anyhow::anyhow!("Missing talker.model.norm.weight"))?;
        let hidden_size = norm_weight.dim(0)?;
        let config = if hidden_size == 2048 {
            TalkerConfig::custom_voice()
        } else {
            TalkerConfig::default()
        };
        Self::from_weights_with_config(weights, config, device)
    }

    /// Load model with explicit config
    pub fn from_weights_with_config(
        weights: &HashMap<String, Tensor>,
        config: TalkerConfig,
        device: &Device,
    ) -> Result<Self> {
        Self::from_weights_with_config_dtype(weights, config, device, DType::F32)
    }

    /// Load model with explicit config and dtype (use BF16 on CUDA for half-precision inference)
    pub fn from_weights_with_config_dtype(
        weights: &HashMap<String, Tensor>,
        config: TalkerConfig,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let vb = VarBuilder::from_tensors(weights.clone(), dtype, device);
        let talker = vb.pp("talker");
        let model = talker.pp("model");
        let layer_config = config.to_layer_config();

        let text_embedding = embedding(
            config.text_vocab_size,
            config.text_embed_dim,
            model.pp("text_embedding"),
        )?;
        let text_projection = TextProjection::new(&config, talker.pp("text_projection"))?;
        let codec_embedding = embedding(
            config.codec_vocab_size,
            config.hidden_size,
            model.pp("codec_embedding"),
        )?;
        let norm = rms_norm(config.hidden_size, config.rms_norm_eps, model.pp("norm"))?;
        let codec_head = linear_no_bias(
            config.hidden_size,
            config.codec_vocab_size,
            talker.pp("codec_head"),
        )?;

        let layers = (0..config.num_hidden_layers)
            .map(|i| DecoderLayer::new(&layer_config, model.pp(format!("layers.{}", i))))
            .collect::<Result<Vec<_>>>()?;

        // RoPE - use MRoPE if mrope_section is configured
        let rope = if let Some(mrope_section) = config.mrope_section {
            RoPEType::Multimodal(MRoPE::new(
                config.head_dim,
                config.rope_theta,
                mrope_section,
                device,
            )?)
        } else {
            RoPEType::Standard(RotaryEmbedding::new(
                config.head_dim,
                config.max_position_embeddings,
                config.rope_theta,
                device,
            )?)
        };

        let layer_devices = vec![device.clone(); config.num_hidden_layers];
        Ok(Self {
            text_embedding,
            text_projection,
            codec_embedding,
            layers,
            norm,
            codec_head,
            rope,
            config,
            device: device.clone(),
            input_device: device.clone(),
            rope_gpu: None,
            layer_devices,
        })
    }

    /// Sharded constructor: load most weights on CPU, move the first `gpu_layer_count`
    /// transformer layers to `device` (if it's a CUDA/Metal device). This implements
    /// the "GPU prefix" policy: Input Stack + Layers [0..k] on GPU, Layers [k..N] +
    /// Output Stack on CPU.
    pub fn from_weights_with_config_sharded(
        weights: &HashMap<String, Tensor>,
        config: TalkerConfig,
        device: &Device,
        gpu_layer_count: usize,
    ) -> Result<Self> {
        let gpu_dtype = if device.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        };

        // Decide which device for the input stack
        let input_dev = if gpu_layer_count > 0 {
            device
        } else {
            &Device::Cpu
        };
        let input_dtype = if input_dev.is_cuda() {
            gpu_dtype
        } else {
            DType::F32
        };

        let vb_input = VarBuilder::from_tensors(weights.clone(), input_dtype, input_dev);
        let talker_input = vb_input.pp("talker");
        let model_input = talker_input.pp("model");

        let layer_config = config.to_layer_config();

        // 1. Core input components
        let text_embedding = embedding(
            config.text_vocab_size,
            config.text_embed_dim,
            model_input.pp("text_embedding"),
        )?;
        let text_projection = TextProjection::new(&config, talker_input.pp("text_projection"))?;
        let codec_embedding = embedding(
            config.codec_vocab_size,
            config.hidden_size,
            model_input.pp("codec_embedding"),
        )?;

        // 2. Transformer layers (prefix on GPU, rest on CPU)
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut layer_devices = Vec::with_capacity(config.num_hidden_layers);

        for i in 0..config.num_hidden_layers {
            let layer_dev = if i < gpu_layer_count {
                device
            } else {
                &Device::Cpu
            };
            let layer_dtype = if layer_dev.is_cuda() {
                gpu_dtype
            } else {
                DType::F32
            };

            let prefix = format!("talker.model.layers.{}.", i);
            let layer_w = weights
                .iter()
                .filter_map(|(k, v)| {
                    k.strip_prefix(&prefix)
                        .map(|stripped| (stripped.to_string(), v.clone()))
                })
                .collect();

            let vb_layer = VarBuilder::from_tensors(layer_w, layer_dtype, layer_dev);
            layers.push(DecoderLayer::new(&layer_config, vb_layer)?);
            layer_devices.push(layer_dev.clone());
        }

        // 3. Final norm and head on the PRIMARY device (usually GPU if available/requested)
        let norm_dev = if gpu_layer_count > 0 {
            device
        } else {
            &Device::Cpu
        };
        let norm_dtype = if norm_dev.is_cuda() {
            gpu_dtype
        } else {
            DType::F32
        };

        let vb_norm = VarBuilder::from_tensors(weights.clone(), norm_dtype, norm_dev);
        let talker_norm = vb_norm.pp("talker");
        let model_norm = talker_norm.pp("model");

        let norm = rms_norm(config.hidden_size, config.rms_norm_eps, model_norm.pp("norm"))?;
        let codec_head = linear_no_bias(
            config.hidden_size,
            config.codec_vocab_size,
            talker_norm.pp("codec_head"),
        )?;

        // 4. RoPE copies
        let rope = if let Some(mrope_section) = config.mrope_section {
            RoPEType::Multimodal(MRoPE::new(
                config.head_dim,
                config.rope_theta,
                mrope_section,
                &Device::Cpu,
            )?)
        } else {
            RoPEType::Standard(RotaryEmbedding::new(
                config.head_dim,
                config.max_position_embeddings,
                config.rope_theta,
                &Device::Cpu,
            )?)
        };

        let mut rope_gpu = None;
        if gpu_layer_count > 0 && device.is_cuda() {
            rope_gpu = Some(if let Some(mrope_section) = config.mrope_section {
                RoPEType::Multimodal(MRoPE::new(
                    config.head_dim,
                    config.rope_theta,
                    mrope_section,
                    device,
                )?)
            } else {
                RoPEType::Standard(RotaryEmbedding::new(
                    config.head_dim,
                    config.max_position_embeddings,
                    config.rope_theta,
                    device,
                )?)
            });
        }

        Ok(Self {
            text_embedding,
            text_projection,
            codec_embedding,
            layers,
            norm,
            codec_head,
            rope,
            rope_gpu,
            config,
            device: norm_dev.clone(), // Model "primary" device for final logic (norm/head)
            input_device: input_dev.clone(),
            layer_devices,
        })
    }

    /// Prefill for CustomVoice model with speaker and language
    ///
    /// Constructs the full input sequence matching the Python implementation:
    /// - Positions 0-2: role prefix (text_proj of im_start, assistant, newline)
    /// - Positions 3-8: tts_pad/tts_bos ADDED with codec embeddings
    ///   - 3: tts_pad + codec_think
    ///   - 4: tts_pad + codec_think_bos
    ///   - 5: tts_pad + language_id
    ///   - 6: tts_pad + codec_think_eos
    ///   - 7: tts_pad + speaker
    ///   - 8: tts_bos + codec_pad
    /// - Position 9: first_text_proj + codec_bos
    ///
    /// Returns (hidden_states, logits) for generation.
    pub fn prefill_custom_voice(
        &self,
        text_tokens: &[u32],
        speaker: Speaker,
        language: Language,
        kv_caches: &mut [AnyKVCache],
    ) -> Result<(Tensor, Tensor)> {
        use codec_tokens::*;

        let role_prefix_hidden = self.build_role_prefix()?;

        // Codec: [think, think_bos, lang, think_eos, speaker, pad, bos]
        let codec_ids = Tensor::new(
            &[
                CODEC_THINK,
                CODEC_THINK_BOS,
                language.token_id(),
                CODEC_THINK_EOS,
                speaker.token_id(),
                CODEC_PAD,
                CODEC_BOS,
            ],
            &self.input_device,
        )?;
        let codec_embed = self.codec_embedding.forward(&codec_ids)?.unsqueeze(0)?;

        // 5 × tts_pad + 1 × tts_bos overlaid on first 6 codec tokens
        let tts_text_embed = self.build_tts_pad_bos(5)?;
        let codec_first6 = codec_embed.i((.., ..6, ..))?;
        let codec_hidden = tts_text_embed.add(&codec_first6)?;

        let mut hidden = Tensor::cat(&[&role_prefix_hidden, &codec_hidden], 1)?;

        // First text token + codec_bos
        let codec_bos_embed = codec_embed.i((.., 6..7, ..))?;
        if let Some(combined) = self.build_first_text_combined(text_tokens, &codec_bos_embed)? {
            hidden = Tensor::cat(&[&hidden, &combined], 1)?;
        }

        self.run_prefill_layers(hidden, kv_caches)
    }

    /// Prefill for voice cloning (x_vector_only mode).
    ///
    /// Same structure as `prefill_custom_voice` but replaces the discrete speaker
    /// token with a continuous speaker embedding from the ECAPA-TDNN encoder.
    ///
    /// The codec sequence becomes:
    /// `[think, think_bos, lang, think_eos, SPEAKER_EMBED, pad, bos]`
    ///
    /// When `icl_mode` is `true`, the final position (first_text + codec_bos) is
    /// omitted — that content moves into the ICL prompt instead, matching the
    /// Python reference implementation (9 positions vs 10).
    ///
    /// # Arguments
    /// * `text_tokens` — tokenized target text
    /// * `speaker_embed` — speaker embedding from the encoder, shape `[hidden_size]`
    /// * `language` — target language
    /// * `icl_mode` — if true, omit position 9 (first_text + codec_bos)
    /// * `kv_caches` — KV caches to populate
    pub fn prefill_voice_clone(
        &self,
        text_tokens: &[u32],
        speaker_embed: &Tensor,
        language: Language,
        icl_mode: bool,
        kv_caches: &mut [AnyKVCache],
    ) -> Result<(Tensor, Tensor)> {
        use codec_tokens::*;

        let role_prefix_hidden = self.build_role_prefix()?;

        // Codec: [think, think_bos, lang, think_eos] + speaker_embed + [pad, bos]
        let codec_prefix_ids = Tensor::new(
            &[
                CODEC_THINK,
                CODEC_THINK_BOS,
                language.token_id(),
                CODEC_THINK_EOS,
            ],
            &self.input_device,
        )?;
        let codec_prefix_embed = self
            .codec_embedding
            .forward(&codec_prefix_ids)?
            .unsqueeze(0)?;

        let speaker = speaker_embed.reshape((1, 1, self.config.hidden_size))?;

        let codec_suffix_ids = Tensor::new(&[CODEC_PAD, CODEC_BOS], &self.input_device)?;
        let codec_suffix_embed = self
            .codec_embedding
            .forward(&codec_suffix_ids)?
            .unsqueeze(0)?;

        let codec_embed = Tensor::cat(&[&codec_prefix_embed, &speaker, &codec_suffix_embed], 1)?;

        // 5 × tts_pad + 1 × tts_bos overlaid on first 6 codec tokens
        let tts_text_embed = self.build_tts_pad_bos(5)?;
        let codec_first6 = codec_embed.i((.., ..6, ..))?;
        let codec_hidden = tts_text_embed.add(&codec_first6)?;

        let mut hidden = Tensor::cat(&[&role_prefix_hidden, &codec_hidden], 1)?;

        // First text token + codec_bos (skipped in ICL mode)
        if !icl_mode {
            let codec_bos_embed = codec_embed.i((.., 6..7, ..))?;
            if let Some(combined) = self.build_first_text_combined(text_tokens, &codec_bos_embed)? {
                hidden = Tensor::cat(&[&hidden, &combined], 1)?;
            }
        }

        self.run_prefill_layers(hidden, kv_caches)
    }

    /// Prefill for VoiceDesign model with text-described voice conditioning.
    ///
    /// Constructs the full input sequence matching the Python implementation:
    /// - Instruct embedding: text_proj(instruct_tokens) — variable length (N positions)
    /// - Positions 0-2 (relative): role prefix (text_proj of im_start, assistant, newline)
    /// - Positions 3-7: tts_pad/tts_bos ADDED with codec embeddings (no speaker token)
    ///   - 3: tts_pad + codec_think
    ///   - 4: tts_pad + codec_think_bos
    ///   - 5: tts_pad + language_id
    ///   - 6: tts_pad + codec_think_eos
    ///   - 7: tts_bos + codec_pad
    /// - Position 8: first_text_proj + codec_bos
    ///
    /// Key differences from CustomVoice:
    /// - Instruct embedding prepended before role prefix
    /// - No speaker token → codec prefix is 6 tokens not 7
    /// - TTS pad overlay is 4 copies not 5
    ///
    /// Returns (hidden_states, logits) for generation.
    pub fn prefill_voice_design(
        &self,
        text_tokens: &[u32],
        instruct_tokens: &[u32],
        language: Language,
        kv_caches: &mut [AnyKVCache],
    ) -> Result<(Tensor, Tensor)> {
        use codec_tokens::*;

        // Instruct text prefix
        let instruct_embed = self.get_projected_text_embeddings(instruct_tokens)?;

        let role_prefix_hidden = self.build_role_prefix()?;

        // Codec (no speaker): [think, think_bos, lang, think_eos, pad, bos]
        let codec_ids = Tensor::new(
            &[
                CODEC_THINK,
                CODEC_THINK_BOS,
                language.token_id(),
                CODEC_THINK_EOS,
                CODEC_PAD,
                CODEC_BOS,
            ],
            &self.input_device,
        )?;
        let codec_embed = self.codec_embedding.forward(&codec_ids)?.unsqueeze(0)?;

        // 4 × tts_pad + 1 × tts_bos overlaid on first 5 codec tokens
        let tts_text_embed = self.build_tts_pad_bos(4)?;
        let codec_first5 = codec_embed.i((.., ..5, ..))?;
        let codec_hidden = tts_text_embed.add(&codec_first5)?;

        let mut hidden = Tensor::cat(&[&instruct_embed, &role_prefix_hidden, &codec_hidden], 1)?;

        // First text token + codec_bos (index 5)
        let codec_bos_embed = codec_embed.i((.., 5..6, ..))?;
        if let Some(combined) = self.build_first_text_combined(text_tokens, &codec_bos_embed)? {
            hidden = Tensor::cat(&[&hidden, &combined], 1)?;
        }

        self.run_prefill_layers(hidden, kv_caches)
    }

    /// Build ICL (in-context learning) prompt for voice cloning.
    ///
    /// Supports two modes controlled by `non_streaming`:
    ///
    /// **Streaming** (`non_streaming=false`, official Python default):
    /// Text and codec embeddings are aligned element-wise. If one is shorter,
    /// it is padded. Remaining text tokens become trailing context fed during
    /// generation.
    ///
    /// **Non-streaming** (`non_streaming=true`, used by mlx-audio):
    /// Text and codec are kept as separate sequential blocks:
    /// `[text + codec_pad_embed || codec + tts_pad_embed]`. All text is consumed
    /// in the prefix, so trailing is just `tts_pad`. This gives the model complete
    /// context before generation starts.
    ///
    /// # Returns
    /// `(icl_embed, trailing_text_embed)`
    pub fn build_icl_prompt(
        &self,
        target_text_ids: &[u32],
        ref_text_ids: &[u32],
        ref_codec_embeds: &Tensor, // [1, T_ref, hidden]
        non_streaming: bool,
    ) -> Result<(Tensor, Tensor)> {
        use codec_tokens::*;
        use tts_tokens::*;

        // --- 1. Text embeddings: [ref_text, target_text, tts_eos] projected ---
        let mut all_text_ids: Vec<u32> =
            Vec::with_capacity(ref_text_ids.len() + target_text_ids.len() + 1);
        all_text_ids.extend_from_slice(ref_text_ids);
        all_text_ids.extend_from_slice(target_text_ids);
        all_text_ids.push(TTS_EOS);

        let text_embed = self.get_projected_text_embeddings(&all_text_ids)?; // [1, N_text, hidden]
        let n_text = text_embed.dim(1)?;

        // --- 2. Codec embeddings: prepend codec_bos, then ref_codec_embeds ---
        let bos_id = Tensor::new(&[CODEC_BOS], &self.input_device)?;
        let bos_embed = self.codec_embedding.forward(&bos_id)?.unsqueeze(0)?; // [1, 1, hidden]
        let codec_embed = Tensor::cat(&[&bos_embed, ref_codec_embeds], 1)?; // [1, T_ref+1, hidden]
        let n_codec = codec_embed.dim(1)?;

        let tts_pad_embed = self.get_tts_pad_embed()?; // [1, 1, hidden]

        if non_streaming {
            // --- 3a. Non-streaming: sequential [text+codec_pad, codec+tts_pad] ---
            // Each text position gets codec_pad overlay
            let codec_pad_id = Tensor::new(&[CODEC_PAD], &self.input_device)?;
            let codec_pad_embed = self.codec_embedding.forward(&codec_pad_id)?.unsqueeze(0)?;
            let codec_pad_broadcast =
                codec_pad_embed.broadcast_as((1, n_text, self.config.hidden_size))?;
            let text_with_codec_pad = text_embed.add(&codec_pad_broadcast)?;

            // Each codec position gets tts_pad overlay
            let tts_pad_broadcast =
                tts_pad_embed.broadcast_as((1, n_codec, self.config.hidden_size))?;
            let codec_with_tts_pad = codec_embed.add(&tts_pad_broadcast)?;

            let icl_embed = Tensor::cat(&[&text_with_codec_pad, &codec_with_tts_pad], 1)?;
            Ok((icl_embed, tts_pad_embed))
        } else {
            // --- 3b. Streaming: element-wise overlay ---
            if n_text > n_codec {
                let text_head = text_embed.i((.., ..n_codec, ..))?;
                let icl_embed = text_head.add(&codec_embed)?;
                let trailing = text_embed.i((.., n_codec.., ..))?;
                Ok((icl_embed, trailing))
            } else {
                let pad_count = n_codec - n_text;
                let padded_text = if pad_count > 0 {
                    let pad_broadcast =
                        tts_pad_embed.broadcast_as((1, pad_count, self.config.hidden_size))?;
                    Tensor::cat(&[&text_embed, &pad_broadcast], 1)?
                } else {
                    text_embed
                };
                let icl_embed = padded_text.add(&codec_embed)?;
                Ok((icl_embed, tts_pad_embed))
            }
        }
    }

    /// Generate step with pre-built input embedding
    ///
    /// This allows the caller to build the full input embedding externally
    /// (e.g., semantic_embed + acoustic_embeds + text_embed for CustomVoice).
    pub fn generate_step_with_embed(
        &self,
        input_embed: &Tensor,
        kv_caches: &mut [AnyKVCache],
        offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        // Single token attending to all previous positions via KV cache —
        // no masking needed (causal mask for seq_len=1 is all zeros).
        let mut hidden = input_embed.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            let layer_dev = self
                .layer_devices
                .get(i)
                .cloned()
                .unwrap_or_else(|| self.device.clone());
            hidden = self.move_hidden_to_device(hidden, &layer_dev)?;
            let rope_ref = if layer_dev.is_cuda() {
                self.rope_gpu.as_ref().unwrap_or(&self.rope)
            } else {
                &self.rope
            };
            hidden = layer.forward(&hidden, rope_ref, None, Some(&mut kv_caches[i]), offset)?;
        }

        // Ensure hidden is on the model's primary device for norm/head
        hidden = self.move_hidden_to_device(hidden, &self.device)?;

        // Final norm
        hidden = self.norm.forward(&hidden)?;

        // Get logits
        let logits = self.codec_head.forward(&hidden)?;

        Ok((hidden, logits))
    }

    /// Build the role prefix embeddings: text_proj([im_start, assistant, newline]).
    ///
    /// Returns a `[1, 3, hidden_size]` tensor used at the start of every prefill variant.
    fn build_role_prefix(&self) -> Result<Tensor> {
        use special_tokens::*;
        let role_prefix_ids = Tensor::new(&[IM_START, ASSISTANT, NEWLINE], &self.input_device)?;
        let role_prefix_embed = self.text_embedding.forward(&role_prefix_ids)?;
        let role_prefix_embed = role_prefix_embed.unsqueeze(0)?;
        self.text_projection.forward(&role_prefix_embed)
    }

    /// Build tts_pad (projected, count copies) and tts_bos (projected, 1 copy).
    ///
    /// Returns a `[1, pad_count + 1, hidden_size]` tensor of
    /// `[tts_pad × pad_count, tts_bos × 1]`.
    fn build_tts_pad_bos(&self, pad_count: usize) -> Result<Tensor> {
        use tts_tokens::*;
        let tts_pad_id = Tensor::new(&[TTS_PAD], &self.input_device)?;
        let tts_pad_embed = self.text_embedding.forward(&tts_pad_id)?.unsqueeze(0)?;
        let tts_pad_proj = self.text_projection.forward(&tts_pad_embed)?;

        let tts_bos_id = Tensor::new(&[TTS_BOS], &self.input_device)?;
        let tts_bos_embed = self.text_embedding.forward(&tts_bos_id)?.unsqueeze(0)?;
        let tts_bos_proj = self.text_projection.forward(&tts_bos_embed)?;

        let tts_pad_expanded =
            tts_pad_proj.broadcast_as((1, pad_count, self.config.hidden_size))?;
        Ok(Tensor::cat(&[&tts_pad_expanded, &tts_bos_proj], 1)?)
    }

    /// Build first text token combined with codec_bos embedding.
    ///
    /// Returns `Some([1, 1, hidden_size])` if text_tokens is non-empty, `None` otherwise.
    fn build_first_text_combined(
        &self,
        text_tokens: &[u32],
        codec_bos_embed: &Tensor,
    ) -> Result<Option<Tensor>> {
        if text_tokens.is_empty() {
            return Ok(None);
        }
        let first_text_id = Tensor::new(&[text_tokens[0]], &self.input_device)?;
        let first_text_embed = self.text_embedding.forward(&first_text_id)?.unsqueeze(0)?;
        let first_text_proj = self.text_projection.forward(&first_text_embed)?;
        Ok(Some(first_text_proj.add(codec_bos_embed)?))
    }

    /// Raw forward pass: embed input_ids and run through all layers.
    ///
    /// Returns logits for the full sequence (no KV cache).
    /// This is a low-level method for reference validation; prefer the
    /// mode-specific prefill methods for actual generation.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let embed = self.text_embedding.forward(input_ids)?;
        let projected = self.text_projection.forward(&embed)?;

        let seq_len = projected.dim(1)?;
        let mask = self.create_causal_mask(seq_len, 0)?;

        let mut hidden = projected;
        for layer in &self.layers {
            hidden = layer.forward(&hidden, &self.rope, Some(&mask), None, 0)?;
        }
        hidden = self.norm.forward(&hidden)?;
        Ok(self.codec_head.forward(&hidden)?)
    }

    /// Raw prefill: embed input_ids, run through layers, populate KV caches.
    ///
    /// Returns `(hidden_states, logits)` where logits are for the last position only.
    /// This is a low-level method for reference validation; prefer the
    /// mode-specific prefill methods for actual generation.
    pub fn prefill(
        &self,
        input_ids: &Tensor,
        kv_caches: &mut [AnyKVCache],
    ) -> Result<(Tensor, Tensor)> {
        let embed = self.text_embedding.forward(input_ids)?;
        let projected = self.text_projection.forward(&embed)?;
        self.run_prefill_layers(projected, kv_caches)
    }

    /// Run prefill through all layers: causal mask → layers → norm → logits.
    ///
    /// Returns `(hidden_states, logits)` for the full sequence.
    fn run_prefill_layers(
        &self,
        mut hidden: Tensor,
        kv_caches: &mut [AnyKVCache],
    ) -> Result<(Tensor, Tensor)> {
        let seq_len = hidden.dim(1)?;

        for (i, layer) in self.layers.iter().enumerate() {
            let layer_dev = self
                .layer_devices
                .get(i)
                .cloned()
                .unwrap_or_else(|| self.device.clone());

            // Ensure hidden on the layer device
            hidden = self.move_hidden_to_device(hidden, &layer_dev)?;

            // Create causal mask on the same device as the layer
            let mut mask = super::transformer::create_causal_mask(seq_len, 0, &layer_dev)?;
            mask = mask.to_dtype(hidden.dtype())?;

            let rope_ref = if layer_dev.is_cuda() {
                self.rope_gpu.as_ref().unwrap_or(&self.rope)
            } else {
                &self.rope
            };

            hidden = layer.forward(&hidden, rope_ref, Some(&mask), Some(&mut kv_caches[i]), 0)?;
        }

        // Move hidden back to primary device for norm/head
        hidden = self.move_hidden_to_device(hidden, &self.device)?;

        hidden = self.norm.forward(&hidden)?;

        let last_hidden = hidden.i((.., seq_len - 1..seq_len, ..))?;
        let logits = self.codec_head.forward(&last_hidden)?;

        Ok((hidden, logits))
    }

    /// Get the projected text embedding for a single special token.
    ///
    /// Returns a `[1, 1, hidden_size]` tensor.
    fn get_projected_special_embed(&self, token_id: u32) -> Result<Tensor> {
        let id = Tensor::new(&[token_id], &self.input_device)?;
        let embed = self.text_embedding.forward(&id)?.unsqueeze(0)?;
        self.text_projection.forward(&embed)
    }

    /// Get tts_pad text embedding (projected).
    ///
    /// This is added to codec embeddings during generation after trailing text is exhausted.
    pub fn get_tts_pad_embed(&self) -> Result<Tensor> {
        self.get_projected_special_embed(tts_tokens::TTS_PAD)
    }

    /// Get tts_eos text embedding (projected).
    ///
    /// This marks the end of text input.
    pub fn get_tts_eos_embed(&self) -> Result<Tensor> {
        self.get_projected_special_embed(tts_tokens::TTS_EOS)
    }

    /// Get projected text embeddings for a sequence of token IDs
    ///
    /// Returns [1, seq_len, hidden_size] tensor of projected text embeddings.
    pub fn get_projected_text_embeddings(&self, token_ids: &[u32]) -> Result<Tensor> {
        if token_ids.is_empty() {
            // Return empty tensor with correct shape and matching dtype
            let dtype = self.text_embedding.embeddings().dtype();
            return Ok(Tensor::zeros(
                (1, 0, self.config.hidden_size),
                dtype,
                &self.input_device,
            )?);
        }

        let ids_tensor = Tensor::new(token_ids, &self.input_device)?;
        let embeds = self.text_embedding.forward(&ids_tensor)?;
        let embeds = embeds.unsqueeze(0)?; // [1, seq_len, text_embed_dim]
        self.text_projection.forward(&embeds)
    }

    fn create_causal_mask(&self, seq_len: usize, offset: usize) -> Result<Tensor> {
        super::transformer::create_causal_mask(seq_len, offset, &self.device)
    }

    /// Create new KV caches for generation.
    ///
    /// Allocates each layer's cache on its assigned `layer_devices[i]`.
    pub fn new_kv_caches(&self, max_seq: usize) -> Vec<AnyKVCache> {
        let dtype = self.codec_head.weight().dtype();
        (0..self.config.num_hidden_layers)
            .map(|i| {
                let dev = &self.layer_devices[i];
                if (dev.is_cuda() || dev.is_metal()) && max_seq > 0 {
                    PreAllocKVCache::new(
                        1, // batch
                        self.config.num_key_value_heads,
                        max_seq,
                        self.config.head_dim,
                        dtype,
                        dev,
                    )
                    .map(AnyKVCache::PreAlloc)
                    .unwrap_or_else(|_| AnyKVCache::Concat(KVCache::new()))
                } else {
                    AnyKVCache::Concat(KVCache::new())
                }
            })
            .collect()
    }

    /// Get codec embedding for a token (used by code predictor)
    pub fn get_codec_embedding(&self, token_id: u32) -> Result<Tensor> {
        let token_tensor = Tensor::new(&[token_id], &self.device)?;
        let embed = self.codec_embedding.forward(&token_tensor)?;
        Ok(embed.unsqueeze(0)?) // [1, 1, hidden_size]
    }

    /// Look up codec embedding from a GPU-resident token tensor.
    ///
    /// Avoids the CPU→GPU roundtrip of creating a new tensor from a u32.
    /// `token` should be a scalar or 1-element tensor of token indices.
    pub fn get_codec_embedding_from_tensor(&self, token: &Tensor) -> Result<Tensor> {
        let token = token.flatten_all()?;
        let embed = self.codec_embedding.forward(&token)?;
        Ok(embed.unsqueeze(0)?) // [1, 1, hidden_size]
    }

    /// Get config
    pub fn config(&self) -> &TalkerConfig {
        &self.config
    }

    /// Get an iterator over transformer layers (for running ICL extension passes).
    pub fn layers_iter(&self) -> impl Iterator<Item = &DecoderLayer> {
        self.layers.iter()
    }

    /// Get a reference to the rotary position embedding.
    pub fn rope(&self) -> &RoPEType {
        &self.rope
    }

    /// Apply final RMS norm.
    pub fn apply_norm(&self, hidden: &Tensor) -> Result<Tensor> {
        Ok(self.norm.forward(hidden)?)
    }

    /// Apply codec head (hidden → codec logits).
    pub fn apply_codec_head(&self, hidden: &Tensor) -> Result<Tensor> {
        Ok(self.codec_head.forward(hidden)?)
    }

    fn device_compute_dtype(&self, device: &Device) -> DType {
        if device.is_cuda() || device.is_metal() {
            self.codec_head.weight().dtype()
        } else {
            DType::F32
        }
    }

    fn move_hidden_to_device(&self, hidden: Tensor, device: &Device) -> Result<Tensor> {
        let hidden = hidden.to_device(device)?;
        let target_dtype = self.device_compute_dtype(device);
        if hidden.dtype() == target_dtype {
            Ok(hidden)
        } else {
            Ok(hidden.to_dtype(target_dtype)?)
        }
    }

    /// Embed a batch of codec tokens.
    ///
    /// # Arguments
    /// * `token_ids` — 1-D tensor of codec token IDs, shape `[T]`
    ///
    /// # Returns
    /// Tensor of shape `[1, T, hidden_size]`
    pub fn get_codec_embedding_batch(&self, token_ids: &Tensor) -> Result<Tensor> {
        let embed = self.codec_embedding.forward(token_ids)?; // [T, hidden_size]
        Ok(embed.unsqueeze(0)?) // [1, T, hidden_size]
    }

    /// Estimate byte sizes for each transformer layer and associated KV cache.
    ///
    /// Returns a `Vec<usize>` where element i is (param_bytes + kv_cache_bytes).
    pub fn estimate_layer_total_bytes(
        weights: &std::collections::HashMap<String, Tensor>,
        config: &TalkerConfig,
        max_seq: usize,
    ) -> Result<Vec<usize>> {
        fn dtype_size(dt: CDType) -> usize {
            match dt {
                CDType::BF16 | CDType::F16 => 2,
                CDType::F32 | CDType::I32 | CDType::U32 => 4,
                CDType::I64 => 8,
                CDType::U8 => 1,
                _ => 4,
            }
        }

        let mut sizes = vec![0usize; config.num_hidden_layers];
        for (k, t) in weights.iter() {
            for i in 0..config.num_hidden_layers {
                let prefix = format!("talker.model.layers.{}.", i);
                if k.starts_with(&prefix) {
                    let mut nelems: usize = 1;
                    for d in t.dims() {
                        nelems = nelems.saturating_mul((*d) as usize);
                    }
                    let b = nelems.saturating_mul(dtype_size(t.dtype()));
                    sizes[i] = sizes[i].saturating_add(b);
                    break;
                }
            }
        }

        // Add pre-allocated KV cache footprint (2 * batch * heads * max_seq * dim * dtype_size)
        // Typically BF16 = 2 bytes.
        let kv_bytes = 2 * 1 * config.num_key_value_heads * max_seq * config.head_dim * 2;
        for i in 0..config.num_hidden_layers {
            sizes[i] = sizes[i].saturating_add(kv_bytes);
        }

        Ok(sizes)
    }

    /// Estimate total bytes for the talker input stack (embeddings + projection).
    pub fn estimate_input_stack_bytes(
        weights: &std::collections::HashMap<String, Tensor>,
    ) -> usize {
        let mut total = 0;
        let prefixes = ["talker.model.text_embedding.", "talker.text_projection.", "talker.model.codec_embedding."];
        for (k, t) in weights.iter() {
            if prefixes.iter().any(|p| k.starts_with(p)) {
                let nelems: usize = t.dims().iter().map(|d| *d as usize).product();
                total += nelems * 2; // Assume BF16 target
            }
        }
        total
    }

    /// Estimate total bytes for the talker output stack (final norm + codec head).
    pub fn estimate_output_stack_bytes(
        weights: &std::collections::HashMap<String, Tensor>,
    ) -> usize {
        let mut total = 0;
        let prefixes = ["talker.model.norm.", "talker.codec_head."];
        for (k, t) in weights.iter() {
            if prefixes.iter().any(|p| k.starts_with(p)) {
                let nelems: usize = t.dims().iter().map(|d| *d as usize).product();
                total += nelems * 2; // Assume BF16 target when the output stack is on GPU.
            }
        }

        total
    }

    /// Choose how many prefix layers to place on GPU given a byte budget.
    ///
    /// We'll pick the largest contiguous prefix (first k layers) such that:
    /// (input_stack_size + sum(layers[0..k])) <= budget_bytes.
    pub fn choose_prefix_layers_for_budget(
        input_stack_size: usize,
        layer_sizes: &[usize],
        budget_bytes: usize,
    ) -> usize {
        let mut sum = input_stack_size;
        let mut k = 0usize;
        for size in layer_sizes.iter() {
            if sum.saturating_add(*size) > budget_bytes {
                break;
            }
            sum = sum.saturating_add(*size);
            k += 1;
        }
        k
    }

    /// Estimate byte sizes for each transformer layer from a weights map.
    ///
    /// DEPRECATED: use `estimate_layer_total_bytes` instead.
    pub fn estimate_layer_weight_bytes(
        weights: &std::collections::HashMap<String, Tensor>,
        config: &TalkerConfig,
    ) -> Result<Vec<usize>> {
        Self::estimate_layer_total_bytes(weights, config, 0)
    }

    /// Choose how many tail layers to place on a device given a byte budget.
    ///
    /// DEPRECATED: use `choose_prefix_layers_for_budget` instead.
    pub fn choose_tail_layers_for_budget(layer_sizes: &[usize], budget_bytes: usize) -> usize {
        let mut sum = 0usize;
        let mut k = 0usize;
        for size in layer_sizes.iter().rev() {
            if sum.saturating_add(*size) > budget_bytes {
                break;
            }
            sum = sum.saturating_add(*size);
            k += 1;
        }
        k
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};
    use std::collections::HashMap;

    #[test]
    fn test_talker_config_default() {
        let config = TalkerConfig::default();
        assert_eq!(config.text_vocab_size, 151936);
        assert_eq!(config.hidden_size, 1024);
        assert_eq!(config.num_hidden_layers, 28);
        assert_eq!(config.num_attention_heads, 16);
        assert_eq!(config.num_key_value_heads, 8);
        assert_eq!(config.head_dim, 128);
    }

    #[test]
    fn test_language_from_str() {
        assert_eq!("english".parse::<Language>().unwrap(), Language::English);
        assert_eq!("en".parse::<Language>().unwrap(), Language::English);
        assert_eq!("CHINESE".parse::<Language>().unwrap(), Language::Chinese);
        assert_eq!("ja".parse::<Language>().unwrap(), Language::Japanese);
        assert_eq!("ko".parse::<Language>().unwrap(), Language::Korean);
        assert_eq!("de".parse::<Language>().unwrap(), Language::German);
        assert_eq!("fr".parse::<Language>().unwrap(), Language::French);
        assert_eq!("ru".parse::<Language>().unwrap(), Language::Russian);
        assert_eq!("pt".parse::<Language>().unwrap(), Language::Portuguese);
        assert_eq!("es".parse::<Language>().unwrap(), Language::Spanish);
        assert_eq!("it".parse::<Language>().unwrap(), Language::Italian);
        assert!("klingon".parse::<Language>().is_err());
    }

    #[test]
    fn test_speaker_from_str() {
        assert_eq!("ryan".parse::<Speaker>().unwrap(), Speaker::Ryan);
        assert_eq!("SERENA".parse::<Speaker>().unwrap(), Speaker::Serena);
        assert_eq!("vivian".parse::<Speaker>().unwrap(), Speaker::Vivian);
        assert_eq!("aiden".parse::<Speaker>().unwrap(), Speaker::Aiden);
        assert_eq!("uncle_fu".parse::<Speaker>().unwrap(), Speaker::UncleFu);
        assert_eq!("unclefu".parse::<Speaker>().unwrap(), Speaker::UncleFu);
        assert_eq!("ono_anna".parse::<Speaker>().unwrap(), Speaker::OnoAnna);
        assert_eq!("onoanna".parse::<Speaker>().unwrap(), Speaker::OnoAnna);
        assert_eq!("sohee".parse::<Speaker>().unwrap(), Speaker::Sohee);
        assert_eq!("eric".parse::<Speaker>().unwrap(), Speaker::Eric);
        assert_eq!("dylan".parse::<Speaker>().unwrap(), Speaker::Dylan);
        assert!("unknown".parse::<Speaker>().is_err());
    }

    #[test]
    fn test_language_token_ids() {
        assert_eq!(Language::English.token_id(), 2050);
        assert_eq!(Language::Chinese.token_id(), 2055);
    }

    #[test]
    fn test_speaker_native_language() {
        assert_eq!(Speaker::Ryan.native_language(), Language::English);
        assert_eq!(Speaker::Serena.native_language(), Language::Chinese);
        assert_eq!(Speaker::OnoAnna.native_language(), Language::Japanese);
        assert_eq!(Speaker::Sohee.native_language(), Language::Korean);
    }

    #[test]
    fn test_choose_prefix_layers_for_budget_boundaries() {
        let input_stack_size = 100;
        let layer_sizes = vec![50, 70, 10];

        assert_eq!(TalkerModel::choose_prefix_layers_for_budget(input_stack_size, &layer_sizes, 99), 0);
        assert_eq!(TalkerModel::choose_prefix_layers_for_budget(input_stack_size, &layer_sizes, 100), 0);
        assert_eq!(TalkerModel::choose_prefix_layers_for_budget(input_stack_size, &layer_sizes, 150), 1);
        assert_eq!(TalkerModel::choose_prefix_layers_for_budget(input_stack_size, &layer_sizes, 219), 1);
        assert_eq!(TalkerModel::choose_prefix_layers_for_budget(input_stack_size, &layer_sizes, 220), 2);
        assert_eq!(TalkerModel::choose_prefix_layers_for_budget(input_stack_size, &layer_sizes, 230), 3);
    }

    #[test]
    fn test_estimate_input_stack_bytes_counts_expected_prefixes() {
        let device = Device::Cpu;
        let mut weights = HashMap::new();
        weights.insert(
            "talker.model.text_embedding.weight".to_string(),
            Tensor::zeros((3, 4), DType::F32, &device).unwrap(),
        );
        weights.insert(
            "talker.text_projection.weight".to_string(),
            Tensor::zeros((4, 5), DType::F32, &device).unwrap(),
        );
        weights.insert(
            "talker.model.codec_embedding.weight".to_string(),
            Tensor::zeros((2, 3), DType::F32, &device).unwrap(),
        );
        weights.insert(
            "talker.model.layers.0.self_attn.q_proj.weight".to_string(),
            Tensor::zeros((99, 1), DType::F32, &device).unwrap(),
        );

        assert_eq!(TalkerModel::estimate_input_stack_bytes(&weights), (12 + 20 + 6) * 2);
    }

    #[test]
    fn test_estimate_layer_total_bytes_includes_kv_cache() {
        let device = Device::Cpu;
        let config = TalkerConfig {
            num_hidden_layers: 2,
            num_key_value_heads: 2,
            head_dim: 4,
            ..TalkerConfig::default()
        };
        let max_seq = 16;
        let kv_bytes = 2 * config.num_key_value_heads * max_seq * config.head_dim * 2;

        let mut weights = HashMap::new();
        weights.insert(
            "talker.model.layers.0.self_attn.q_proj.weight".to_string(),
            Tensor::zeros((2, 4), DType::F32, &device).unwrap(),
        );
        weights.insert(
            "talker.model.layers.1.mlp.down_proj.weight".to_string(),
            Tensor::zeros((3, 4), DType::F32, &device).unwrap(),
        );

        let sizes = TalkerModel::estimate_layer_total_bytes(&weights, &config, max_seq).unwrap();
        assert_eq!(sizes.len(), 2);
        assert_eq!(sizes[0], (2 * 4 * 4) + kv_bytes);
        assert_eq!(sizes[1], (3 * 4 * 4) + kv_bytes);
    }
}
