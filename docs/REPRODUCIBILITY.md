# Reproducibility notes

The original research code was developed across multiple GPU environments and therefore contained machine-specific root detection and separate Hugging Face/vLLM scripts. The public release removes those paths and exposes the runtime as a backend (`--backend hf` or `--backend vllm`) while sharing prompts, parsing, degradation logic, output schemas, and task runners.

Model-specific Hugging Face adapters are kept only where the upstream model API requires them (DeepSeek-OCR, Molmo, Gemma 3, Ministral 3).
