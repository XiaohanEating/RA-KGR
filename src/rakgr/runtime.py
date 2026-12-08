"""运行 SubgraphRAG 官方代码所需的运行环境修正。

官方源码保持原样，所有修正都在加载入口之前完成。

1. 官方 emb.py 用 os.path.join 拼接 HuggingFace 仓库编号，Windows 上会拼出
   反斜杠，被 huggingface_hub 的仓库编号校验拒绝。
2. 官方代码以固定仓库名加载 HuggingFace 资源，无法指定版本。环境变量
   RA_KGR_HF_REVISIONS 以「仓库名=版本提交号」的逗号列表为指定仓库固定版本。
   gte-large-en-v1.5 的仓库在 2026-11-21 改成了只被 transformers 5.18 及以上
   版本识别的模型类型，SubgraphRAG 论文使用的是此前的版本。
3. 环境变量 RA_KGR_HF_KWARGS 以 JSON 指定对某个仓库强制生效的加载参数，用于让
   gte-large-en-v1.5 在没有 xformers 的环境下改用带掩码的标准注意力实现。
"""
import json
import os

import datasets
import transformers

GTE_REPO = 'Alibaba-NLP/gte-large-en-v1.5'
# 论文时期（2024-08-09）的版本提交号，使用远程代码 Alibaba-NLP/new-impl。
GTE_PAPER_REVISION = '104333d6af6f97649377c2afbde10a7704870c7b'

_load_dataset = datasets.load_dataset


def _load_dataset_posix_repo_id(repo_id, *args, **kwargs):
    if isinstance(repo_id, str):
        repo_id = repo_id.replace('\\', '/')
    return _load_dataset(repo_id, *args, **kwargs)


def _pin_hf_resources():
    pairs = [
        item.split('=', 1)
        for item in os.environ.get('RA_KGR_HF_REVISIONS', '').split(',')
        if '=' in item
    ]
    forced = json.loads(os.environ.get('RA_KGR_HF_KWARGS', '{}'))
    if not pairs and not forced:
        return

    def pinned(from_pretrained):
        def wrapper(pretrained_model_name_or_path, *args, **kwargs):
            for repo_id, revision in pairs:
                if pretrained_model_name_or_path == repo_id:
                    kwargs.setdefault('revision', revision)
            kwargs.update(forced.get(pretrained_model_name_or_path, {}))
            return from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        return wrapper

    for cls_name in ['AutoTokenizer', 'AutoConfig', 'AutoModel']:
        cls = getattr(transformers, cls_name, None)
        if cls is not None:
            cls.from_pretrained = pinned(cls.from_pretrained)


def _windows_safe_timestamps():
    """官方 train.py 用「月日-时:分:秒」的时间串做实验目录名，Windows 不允许目录名
    含冒号。只对这一个格式串把冒号换成连字符，其他调用方不受影响。"""
    import time

    _strftime = time.strftime

    def strftime(format, *args):
        out = _strftime(format, *args)
        return out.replace(':', '-') if format == '%b%d-%H:%M:%S' else out

    time.strftime = strftime


def configure():
    """应用全部运行环境修正。幂等。"""
    datasets.load_dataset = _load_dataset_posix_repo_id
    _pin_hf_resources()
    _windows_safe_timestamps()
