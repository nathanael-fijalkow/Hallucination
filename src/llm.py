from __future__ import annotations
from typing import Optional, Tuple, Dict, Any

import google.generativeai as genai
from huggingface_hub import InferenceClient
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
except ImportError:
    AutoModelForCausalLM = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    torch = None  # type: ignore

from .config import get_settings


class LLM:
    def __init__(self):
        self.settings = get_settings()

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        if self.settings.llm_provider == "gemini":
            return self._gemini_generate(prompt, system)
        elif self.settings.llm_provider == "huggingface":
            return self._hf_generate(prompt, system)
        elif self.settings.llm_provider == "local":
            # local generate returns either str or (str, metrics); ensure str
            out = self._local_generate(prompt, system)
            return out[0] if isinstance(out, tuple) else out
        else:
            raise ValueError("Unsupported LLM_PROVIDER")

    def generate_with_logits(
        self, prompt: str, system: Optional[str] = None
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Return text plus optional metrics (local provider only)."""
        if self.settings.llm_provider == "local":
            out = self._local_generate(prompt, system, return_logits=True)
            if isinstance(out, tuple):
                return out
            return out, None
        return self.generate(prompt, system), None

    def _gemini_generate(self, prompt: str, system: Optional[str]) -> str:
        api_key = self.settings.gemini_api_key
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set")
        
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name=self.settings.gemini_model,
            system_instruction=system
        )
        response = model.generate_content(prompt)
        return response.text.strip()

    def _hf_generate(self, prompt: str, system: Optional[str]) -> str:
        if not self.settings.hf_api_key:
            raise RuntimeError("HF_API_KEY not set")
        client = InferenceClient(
            model=self.settings.hf_llm_model,
        )
        messages = []
        # Add the system prompt first, if provided
        if system:
            messages.append({"role": "system", "content": system})
        # Add the user prompt
        messages.append({"role": "user", "content": prompt})
        response = client.chat(messages=messages)
        return response.content.strip()

    # --------------- Local model (Qwen2.5-1.5B) for entropy/logits ---------------
    _local_model = None
    _local_tokenizer = None
    _local_device = "cpu"

    def _ensure_local(self):
        if AutoModelForCausalLM is None or AutoTokenizer is None:
            raise RuntimeError(
                "transformers not installed; install to use local provider"
            )
        if self._local_model is None:
            name = self.settings.local_model
            self._local_tokenizer = AutoTokenizer.from_pretrained(name)

            # Detect device: prefer MPS on Mac, fallback to CPU
            device = "cpu"
            if torch and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            self._local_device = device

            # Load model with float16 on MPS for speed
            kwargs = {}
            if torch and device == "mps":
                kwargs["dtype"] = torch.float16
            
            self._local_model = AutoModelForCausalLM.from_pretrained(
                name,
                **kwargs,
            )
            if torch:
                self._local_model.to(device)
                self._local_model.eval()

    def _local_generate(
        self,
        prompt: str,
        system: Optional[str],
        return_logits: bool = False,
        max_new_tokens: int = 64,
    ) -> str | Tuple[str, Dict[str, Any]]:
        """Local generation; optionally return last-step logits metrics."""
        self._ensure_local()
        tok = self._local_tokenizer
        model = self._local_model
        
        # Format with chat template for instruction-tuned models
        if tok.chat_template:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            full_prompt = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            full_prompt = f"{system}\n{prompt}" if system else prompt
        
        inputs = tok(full_prompt, return_tensors="pt")
        if torch is None:
            raise RuntimeError("torch not available for local model")
        # Keep tensors on the same device as the model for speed
        device = getattr(model, "device", None) or next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.9,
                return_dict_in_generate=True,
                output_scores=True,
            )
        # Decode only the newly generated tokens (after input prompt)
        seq_ids = out.sequences[0]
        gen_ids = seq_ids[input_len:]
        text = tok.decode(gen_ids, skip_special_tokens=True)
        if not return_logits:
            return text
        # Last step scores for token-level metrics
        scores = out.scores[-1]
        return text, {
            "last_step_scores": scores,
        }

    def generate_with_token_probs(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_new_tokens: int = 64,
    ) -> Tuple[str, Dict[str, Any]]:
        """Return generated text plus per-token probabilities and entropies.

        Only supported for local provider (Qwen2.5-1.5B by default). For remote providers falls
        back to simple generate with empty stats dict.
        """
        if self.settings.llm_provider != "local":
            return self.generate(prompt, system), {}
        # Use internal local generation
        self._ensure_local()
        tok = self._local_tokenizer
        model = self._local_model
        
        # Format with chat template for instruction-tuned models
        if tok.chat_template:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            full_prompt = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            full_prompt = f"{system}\n{prompt}" if system else prompt
        
        inputs = tok(full_prompt, return_tensors="pt")
        if torch is None:
            raise RuntimeError("torch not available for local model")
        # Keep tensors on the same device as the model for speed
        device = getattr(model, "device", None) or next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.9,
                return_dict_in_generate=True,
                output_scores=True,
            )
        seq_ids = out.sequences[0]
        gen_ids = seq_ids[input_len:]
        token_texts = tok.convert_ids_to_tokens(gen_ids)
        step_scores = out.scores  # list[tensor] each (1, vocab)
        token_stats = []
        import math
        for i, (token_id, scores) in enumerate(zip(gen_ids, step_scores)):
            probs = torch.softmax(scores[0], dim=-1)
            chosen_prob = float(probs[token_id])
            # entropy base e then convert to bits
            ent_nat = -float(torch.sum(probs * torch.log(probs + 1e-12)))
            ent_bits = ent_nat / math.log(2)
            # rank of chosen token
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            rank = int(
                (sorted_idx == token_id).nonzero(as_tuple=True)[0].item()
            )

            # Get top-N tokens for analysis
            top_n = 20
            top_probs = sorted_probs[:top_n]
            top_indices = sorted_idx[:top_n]
            top_tokens = tok.convert_ids_to_tokens(top_indices)

            token_stats.append(
                {
                    "index": i,
                    "token": token_texts[i],
                    "token_id": int(token_id),
                    "prob": chosen_prob,
                    "logprob": math.log(chosen_prob + 1e-12),
                    "entropy_bits": ent_bits,
                    "rank": rank,
                    "top_tokens": top_tokens,
                    "top_probs": [float(p) for p in top_probs],
                    "top_indices": [int(i) for i in top_indices],
                }
            )
        avg_entropy = (
            sum(d["entropy_bits"] for d in token_stats)
            / max(1, len(token_stats))
        )
        # Decode only the newly generated tokens (after input prompt)
        text = tok.decode(gen_ids, skip_special_tokens=True)
        return text, {
            "token_stats": token_stats,
            "avg_entropy_bits": avg_entropy,
            "num_tokens": len(token_stats),
        }
