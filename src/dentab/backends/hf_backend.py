from __future__ import annotations

import tempfile

from .base import Backend, merge_system_into_user


class HFBackend(Backend):
    """Transformers adapters for the model families used in DenTab experiments."""

    def __init__(self, model_id, **kwargs):
        super().__init__(model_id, **kwargs)
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        self.torch = torch
        self.kind = "generic"
        self.processor = None
        self.tokenizer = None
        self.input_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = self._pick_dtype()
        model_name = model_id.lower()

        if "deepseek-ocr" in model_name:
            self.kind = "deepseek"
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self.model = self._load_deepseek(AutoModel)
            if torch.cuda.is_available():
                self.model = self.model.cuda().to(dtype)
            self.model.eval()
            self.input_device = next(self.model.parameters()).device

        elif "molmo" in model_name:
            self.kind = "molmo"
            self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                torch_dtype="auto",
                device_map="auto" if torch.cuda.is_available() else None,
            ).eval()
            if not torch.cuda.is_available():
                self.model = self.model.to(self.input_device)
            self.input_device = self._infer_input_device()

        elif "gemma-3" in model_name:
            self.kind = "gemma3"
            from transformers import Gemma3ForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = Gemma3ForConditionalGeneration.from_pretrained(
                model_id,
                device_map="auto" if torch.cuda.is_available() else None,
                torch_dtype=dtype,
            ).eval()
            if not torch.cuda.is_available():
                self.model = self.model.to(self.input_device)
            self.input_device = self._infer_input_device()

        elif "ministral-3" in model_name:
            self.kind = "ministral3"
            from transformers import Mistral3ForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = Mistral3ForConditionalGeneration.from_pretrained(
                model_id,
                device_map="auto" if torch.cuda.is_available() else None,
                torch_dtype=dtype,
            ).eval()
            if not torch.cuda.is_available():
                self.model = self.model.to(self.input_device)
            self.input_device = self._infer_input_device()

        else:
            self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                device_map="auto" if torch.cuda.is_available() else None,
                torch_dtype=dtype,
            ).eval()
            if not torch.cuda.is_available():
                self.model = self.model.to(self.input_device)
            self.input_device = self._infer_input_device()

    def _pick_dtype(self):
        if self.torch.cuda.is_available():
            return self.torch.bfloat16 if self.torch.cuda.is_bf16_supported() else self.torch.float16
        return self.torch.float32

    def _load_deepseek(self, auto_model):
        last = None
        for key in ("attn_implementation", "_attn_implementation"):
            for implementation in ("flash_attention_2", "eager"):
                try:
                    return auto_model.from_pretrained(
                        self.model_id,
                        trust_remote_code=True,
                        use_safetensors=True,
                        **{key: implementation},
                    )
                except Exception as exc:
                    last = exc
        raise last

    def _infer_input_device(self):
        device = getattr(self.model, "device", None)
        if device is not None and str(device) != "meta":
            return device
        device_map = getattr(self.model, "hf_device_map", None)
        if isinstance(device_map, dict):
            for value in device_map.values():
                if isinstance(value, str) and value.startswith("cuda"):
                    return self.torch.device(value)
        return self.input_device

    @staticmethod
    def _merge_without_system(messages):
        system = ""
        user_content = None
        for message in messages:
            if message.get("role") == "system":
                content = message.get("content", "")
                if isinstance(content, list):
                    system = "\n".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
                else:
                    system = str(content)
            elif message.get("role") == "user":
                user_content = message.get("content", "")
        return [{"role": "user", "content": merge_system_into_user(system, user_content)}]

    def _decode_chat(self, messages, max_new_tokens):
        processor = self.processor
        try:
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        except Exception:
            inputs = processor.apply_chat_template(
                self._merge_without_system(messages),
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        inputs = {k: (v.to(self.input_device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        model_dtype = getattr(self.model, "dtype", None)
        for key, value in inputs.items():
            # Vision processors return float32 pixels; bf16/fp16 models need them cast.
            if model_dtype is not None and hasattr(value, "is_floating_point") and value.is_floating_point():
                inputs[key] = value.to(model_dtype)
        prompt_len = inputs["input_ids"].shape[-1]
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated = output[0][prompt_len:]
        decode = getattr(processor, "decode", None) or processor.tokenizer.decode
        return decode(generated, skip_special_tokens=True)

    def _deepseek_text(self, system, user, max_new_tokens):
        prompt = (system + "\n\n" + user).strip()
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                prompt = self.tokenizer.apply_chat_template(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.input_device)
        prompt_len = inputs["input_ids"].shape[-1]
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)

    def generate_text(self, system, user, max_new_tokens=512):
        if self.kind == "deepseek":
            return self._deepseek_text(system, user, max_new_tokens)
        return self._decode_chat(
            [
                {"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "text", "text": user}]},
            ],
            max_new_tokens,
        )

    def generate_image(self, image, system, user, max_new_tokens=4096):
        if self.kind == "deepseek":
            with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
                image.convert("RGB").save(tmp.name)
                result = self.model.infer(
                    self.tokenizer,
                    prompt="<image>\n<|grounding|>\n" + system + "\n\n" + user,
                    image_file=tmp.name,
                    output_path="output",
                    base_size=1280,
                    image_size=1280,
                    crop_mode=False,
                    save_results=False,
                    test_compress=True,
                    eval_mode=True,
                )
                return result if isinstance(result, str) else str(result)

        if self.kind == "molmo":
            from transformers import GenerationConfig

            prompt = (system + "\n\n" + user).strip()
            inputs = self.processor.process(images=[image], text=prompt)
            inputs = {k: v.to(self.input_device).unsqueeze(0) for k, v in inputs.items()}
            config = GenerationConfig(max_new_tokens=max_new_tokens, stop_strings="<|endoftext|>")
            with self.torch.inference_mode():
                output = self.model.generate_from_batch(inputs, config, tokenizer=self.processor.tokenizer)
            return self.processor.tokenizer.decode(
                output[0, inputs["input_ids"].size(1) :],
                skip_special_tokens=True,
            )

        return self._decode_chat(
            [
                {"role": "system", "content": [{"type": "text", "text": system}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": user},
                    ],
                },
            ],
            max_new_tokens,
        )

    def close(self):
        try:
            del self.model
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
        except Exception:
            pass
