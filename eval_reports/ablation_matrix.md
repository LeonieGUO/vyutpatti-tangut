# Vyutpatti-Tangut Ablation Matrix (`Tangut-Bench`)

| Experiment | Base Model | LoRA Rank | Regime | Train Loss | Macro Avg | Leipzig Gloss | Phonology | Cloze | UD Parse | Translation | GPU Time (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_7b_r64_distill` | `Qwen/Qwen2.5-7B-Instruct` | 64 | Gold + Distill | 0.3117 | **0.2744** | 0.4077 | 0.2850 | 0.0213 | 0.2640 | 0.3938 | 8677 |
| `qwen25_7b_r32_distill` | `Qwen/Qwen2.5-7B-Instruct` | 32 | Gold + Distill | 0.3457 | **0.2650** | 0.4300 | 0.2200 | 0.0213 | 0.2831 | 0.3705 | 8688 |
| `qwen3_4b_r32_distill` | `Qwen/Qwen3-4B` | 32 | Gold + Distill | 0.3752 | **0.2550** | 0.4521 | 0.2200 | 0.0213 | 0.2444 | 0.3371 | 12243 |
| `qwen25_3b_r32_distill` | `Qwen/Qwen2.5-3B-Instruct` | 32 | Gold + Distill | 0.3907 | **0.2378** | 0.3667 | 0.1950 | 0.0213 | 0.2596 | 0.3464 | 10525 |
| `qwen25_3b_r32_gold` | `Qwen/Qwen2.5-3B-Instruct` | 32 | Gold Only | 0.3717 | **0.2292** | 0.3580 | 0.1662 | 0.0213 | 0.2493 | 0.3511 | 10374 |
| `qwen25_3b_r16_gold` | `Qwen/Qwen2.5-3B-Instruct` | 16 | Gold Only | 0.4118 | **0.1870** | 0.3378 | 0.1237 | 0.0213 | 0.2470 | 0.2051 | 10465 |
