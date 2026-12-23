# Tài liệu gốc

Năm ghi ở đây là năm xuất hiện trên arXiv. Cột cuối là bài giảng dùng tài liệu đó.

| Tài liệu | arXiv | Bài |
|---|---|---|
| Vaswani et al. (2017). *Attention Is All You Need* | [1706.03762](https://arxiv.org/abs/1706.03762) | A1, B1, B2 |
| Shaw, Uszkoreit, Vaswani (2018). *Self-Attention with Relative Position Representations* | [1803.02155](https://arxiv.org/abs/1803.02155) | C1 |
| Dai et al. (2019). *Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context* | [1901.02860](https://arxiv.org/abs/1901.02860) | C1 |
| Raffel et al. (2019). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* | [1910.10683](https://arxiv.org/abs/1910.10683) | C2 |
| Su et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding* | [2104.09864](https://arxiv.org/abs/2104.09864) | D1, D2 |
| Press, Smith, Lewis (2021). *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation* | [2108.12409](https://arxiv.org/abs/2108.12409) | C3 |
| Haviv et al. (2022). *Transformer Language Models without Positional Encodings Still Learn Positional Information* | [2203.16634](https://arxiv.org/abs/2203.16634) | A1, E1 |
| Chi et al. (2022). *KERPLE: Kernelized Relative Positional Embedding for Length Extrapolation* | [2205.09921](https://arxiv.org/abs/2205.09921) | C3, E3 |
| Sun et al. (2022). *A Length-Extrapolatable Transformer* | [2212.10554](https://arxiv.org/abs/2212.10554) | D3 |
| Kazemnejad et al. (2023). *The Impact of Positional Encoding on Length Generalization in Transformers* | [2305.19466](https://arxiv.org/abs/2305.19466) | E1 |
| Chen et al. (2023). *Extending Context Window of Large Language Models via Position Interpolation* | [2306.15595](https://arxiv.org/abs/2306.15595) | D4, E3 |
| Peng et al. (2023). *YaRN: Efficient Context Window Extension of Large Language Models* | [2309.00071](https://arxiv.org/abs/2309.00071) | D4 |
| Heo et al. (2024). *Rotary Position Embedding for Vision Transformer* | [2403.13298](https://arxiv.org/abs/2403.13298) | D5 |
| Ostmeier et al. (2024). *LieRE: Lie Rotational Positional Encodings* | [2406.10322](https://arxiv.org/abs/2406.10322) | D5 |
| Wang et al. (2024). *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution* | [2409.12191](https://arxiv.org/abs/2409.12191) | D5 |
| Barbero et al. (2024). *Round and Round We Go! What makes Rotary Positional Encodings useful?* | [2410.06205](https://arxiv.org/abs/2410.06205) | D2 |
| Zeng et al. (2022). *Are Transformers Effective for Time Series Forecasting?* | [2205.13504](https://arxiv.org/abs/2205.13504) | Ứng dụng |
| Liu et al. (2023). *Lost in the Middle: How Language Models Use Long Contexts* | [2307.03172](https://arxiv.org/abs/2307.03172) | Ứng dụng |
| Hsieh et al. (2024). *RULER: What's the Real Context Size of Your Long-Context Language Models?* | [2404.06654](https://arxiv.org/abs/2404.06654) | Ứng dụng |
| Modarressi et al. (2025). *NoLiMa: Long-Context Evaluation Beyond Literal Matching* | [2502.05167](https://arxiv.org/abs/2502.05167) | Ứng dụng |

Code được đối chiếu: hàm `_relative_position_bucket` trong [Hugging Face Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/t5/modeling_t5.py) (bài C2) và [xpos_relative_position.py](https://github.com/microsoft/torchscale/blob/main/torchscale/component/xpos_relative_position.py) của torchscale (bài D3).
