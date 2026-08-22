from __future__ import annotations

from .base import Backend


def get_stop_strings(model_id: str):
    model = model_id.lower()
    stops = ["```", "<|im_end|>", "<|eot_id|>", "<|end|>", "</s>"]
    if any(name in model for name in ("qwen", "internvl", "deepseek", "dolphin-v2")):
        stops.append("<|endoftext|>")
    return list(dict.fromkeys(stops))


def model_init_overrides(model_id: str):
    model = model_id.lower()
    kwargs = {}
    if "phi-3.5-vision" in model or "phi-3.5" in model:
        kwargs["max_model_len"] = 4096
    if "pixtral" in model:
        kwargs.setdefault("max_model_len", 8192)
    if "lightonocr" in model:
        kwargs.setdefault("max_model_len", 4096)
    if "dolphin-v2" in model:
        kwargs.setdefault("max_model_len", 8192)
    if "qwen3" in model:
        kwargs["max_model_len"] = 32768
    if any(name in model for name in ("qwen2.5-vl", "qwen2-vl", "qwen3-vl", "dolphin-v2")):
        kwargs["mm_processor_kwargs"] = {"min_pixels": 28 * 28, "max_pixels": 1280 * 28 * 28}
    if "deepseek-vl2" in model:
        kwargs["hf_overrides"] = {"architectures": ["DeepseekVLV2ForCausalLM"]}
    return kwargs


def _pick_dtype():
    try:
        import torch
        if torch.cuda.is_available():
            return "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    except Exception:
        pass
    return "auto"


class VLLMBackend(Backend):
    """vLLM adapter used by the DenTab benchmark runners."""

    def __init__(self, model_id, gpu_memory_utilization=0.90, max_model_len=None, **kwargs):
        super().__init__(model_id, **kwargs)
        from vllm import LLM, SamplingParams

        self.SamplingParams = SamplingParams
        options = {
            "trust_remote_code": True,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enforce_eager": True,
            "limit_mm_per_prompt": {"image": 1},
            **model_init_overrides(model_id),
        }
        if max_model_len is not None:
            options["max_model_len"] = max_model_len
        self.llm = LLM(model=model_id, dtype=_pick_dtype(), **options)

    def _sampling(self, max_new_tokens):
        return self.SamplingParams(
            temperature=0,
            top_p=1,
            max_tokens=max_new_tokens,
            repetition_penalty=1.1,
            stop=get_stop_strings(self.model_id),
        )

    def _chat(self, messages, max_new_tokens):
        sampling = self._sampling(max_new_tokens)
        try:
            output = self.llm.chat(messages, sampling_params=sampling, use_tqdm=False)
        except Exception as exc:
            if "Conversation roles must alternate" not in str(exc) and "system" not in str(exc).lower():
                raise
            system = next((m["content"] for m in messages if m.get("role") == "system"), "")
            user = next((m for m in messages if m.get("role") == "user"), None)
            if user is None:
                raise
            content = user["content"]
            if isinstance(content, list):
                content = list(content) + [{"type": "text", "text": str(system)}]
            else:
                content = (str(system) + "\n\n" + str(content)).strip()
            output = self.llm.chat(
                [{"role": "user", "content": content}],
                sampling_params=sampling,
                use_tqdm=False,
            )
        return output[0].outputs[0].text

    def generate_text(self, system, user, max_new_tokens=512):
        return self._chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_new_tokens,
        )

    def generate_image(self, image, system, user, max_new_tokens=4096):
        return self._chat(
            [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_pil", "image_pil": image},
                        {"type": "text", "text": user},
                    ],
                },
            ],
            max_new_tokens,
        )
