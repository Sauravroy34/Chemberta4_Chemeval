import os
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import time
import litellm
from dotenv import load_dotenv
from litellm import completion_cost

from .encoding import encode_messages

load_dotenv(override=True)   # before any GPU count, so CUDA_VISIBLE_DEVICES from .env is honoured
litellm.drop_params = True

if os.environ.get('LANGFUSE_PUBLIC_KEY') and os.environ.get('LANGFUSE_SECRET_KEY'):
    from langfuse import get_client
    LANGFUSE = get_client()
else:
    LANGFUSE = None
    print('WARNING: LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY not set - nothing will be logged to Langfuse')


class ModelInterface:
    def generate(self, sys_prompt: str, user_prompt: str, n: int = 1) -> list[str]:
        raise NotImplementedError


class LiteLLMModel(ModelInterface):
    def __init__(self, model_name, max_new_tokens=None, max_retries=6, **kwargs):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.max_retries = max_retries
        self.cost = 0.0
        self.kwargs = kwargs

    def _params(self, sys_prompt, user_prompt):
        messages = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": user_prompt})
        params = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.kwargs.get("temperature", 0.0),
        }

        # if self.max_new_tokens:
        #     params["max_tokens"] = self.max_new_tokens

        return params

    def generate(self, sys_prompt, user_prompt, n=1) -> list[str]:
        params = self._params(sys_prompt, user_prompt)
        litellm.success_callback = ["langfuse"] if LANGFUSE else []
        litellm.failure_callback = ["langfuse"] if LANGFUSE else []
        outputs = []
        for _ in range(n):
            text = ""
            for attempt in range(self.max_retries):
                try:
                    response = litellm.completion(**params)
                    text = (response.choices[0].message.content or "").strip()
                    try:
                        self.cost += float(completion_cost(completion_response=response))
                    except Exception:
                        pass  # cost tracking must never discard a good answer
                    break
                except Exception as e:
                    print(f"API error on attempt {attempt+1}/{self.max_retries}: {e}")
                    time.sleep(min(2 ** attempt, 30))
            outputs.append(text)
        return outputs


class HuggingFaceModel(ModelInterface):
    def __init__(self, temperature, model_name, max_new_tokens=2048, max_model_len=None,
                 tensor_parallel_size=None):
        import torch
        from vllm import LLM, SamplingParams

        self.SamplingParams = SamplingParams
        self.temperature = temperature
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        # default: all visible GPUs (must divide the model's attention-head count)
        tp = tensor_parallel_size or max(1, torch.cuda.device_count())
        print(f"vLLM tensor_parallel_size => {tp}")
        kw = {"max_model_len": max_model_len} if max_model_len else {}
        self.llm = LLM(model=model_name, trust_remote_code=True, tensor_parallel_size=tp, **kw)
        self.tokenizer = self.llm.get_tokenizer()

    def build_prompt(self, sys_prompt, user_prompt):
        messages = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": user_prompt})

        if "deepseek-v4" in self.model_name.lower():   # encoding.py is the DeepSeek-V4 format only
            return encode_messages(messages, thinking_mode="chat")

        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception as e:  # model without a chat template
            print(f"No chat template, using raw prompt: {e}")
            return (sys_prompt + "\n" if sys_prompt else "") + user_prompt

    def generate_batch(self, sys_prompt, user_prompts) -> list[str]:
        # prompts are already templated (incl. BOS) -> tokenize without adding special tokens again
        prompts = [{"prompt_token_ids": self.tokenizer(self.build_prompt(sys_prompt, u),
                                                       add_special_tokens=False).input_ids}
                   for u in user_prompts]

        params = self.SamplingParams(
            temperature=self.temperature, top_p=1.0, max_tokens=self.max_new_tokens)

        results = self.llm.generate(prompts, params, use_tqdm=True)   # same order as input
        return [r.outputs[0].text.strip() for r in results]

    def generate(self, sys_prompt, user_prompt, n=1) -> list[str]:
        return [self.generate_batch(sys_prompt, [user_prompt])[0] for _ in range(n)]

