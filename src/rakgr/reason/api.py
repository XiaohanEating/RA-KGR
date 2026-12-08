"""以 OpenAI 兼容接口调用大语言模型，并复用官方 llm_inf 的提示词流程。

官方 llm_utils 在模块顶层导入 vLLM（本地显卡放不下 8B 模型的半精度推理），这里
在导入前用一个空壳替换 vLLM 模块，使官方 llm_inf 原样可用；模型名称不含「gpt」，
因此官方代码走 outputs[0].outputs[0].text 的取值路径，本模块的返回对象按此形状构造。
每次调用把接口返回的令牌数记到一个 JSONL 文件里，费用按它结算；续跑时沿用同一个文件。
"""
import json
import os
import sys
import threading
import time
import types

import openai
from openai import OpenAI


def _stub_vllm():
    if 'vllm' in sys.modules:
        return
    stub = types.ModuleType('vllm')
    stub.LLM = object
    stub.SamplingParams = object
    sys.modules['vllm'] = stub


def load_usage(path):
    """把逐次记录的令牌数加总；文件不存在时各项为 0。"""
    total = {'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0}
    if path and os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    total['calls'] += 1
                    total['prompt_tokens'] += row['prompt_tokens']
                    total['completion_tokens'] += row['completion_tokens']
    return total


class ApiLLM:
    def __init__(self, model, base_url, api_key, temperature=0, max_tokens=4000,
                 seed=0, frequency_penalty=0.0, max_retries=6, usage_log=None):
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=300,
                             max_retries=0)
        self.params = dict(model=model, temperature=temperature,
                           max_tokens=max_tokens, seed=seed)
        if frequency_penalty:
            self.params['frequency_penalty'] = frequency_penalty
        self.max_retries = max_retries
        self.usage_lock = threading.Lock()
        self.usage = {'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'retries': 0}
        self.usage_log = usage_log

    def _record(self, usage):
        row = {'prompt_tokens': int(getattr(usage, 'prompt_tokens', 0) or 0),
               'completion_tokens': int(getattr(usage, 'completion_tokens', 0) or 0)}
        with self.usage_lock:
            self.usage['calls'] += 1
            self.usage['prompt_tokens'] += row['prompt_tokens']
            self.usage['completion_tokens'] += row['completion_tokens']
            if self.usage_log:
                with open(self.usage_log, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(row) + '\n')

    def __call__(self, messages):
        """与官方 llm_inf 的调用方式一致：传入对话，返回带 outputs[0].text 的对象。"""
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    messages=messages, **self.params)
                text = response.choices[0].message.content or ''
                self._record(response.usage)
                return [types.SimpleNamespace(
                    outputs=[types.SimpleNamespace(text=text)])]
            except (openai.RateLimitError, openai.APITimeoutError,
                    openai.APIConnectionError, openai.InternalServerError) as error:
                with self.usage_lock:
                    self.usage['retries'] += 1
                wait = min(2 ** attempt * 5, 120)
                print(f'接口暂时不可用（{type(error).__name__}），{wait} 秒后重试',
                      flush=True)
                time.sleep(wait)
        raise RuntimeError('接口重试次数用尽')
