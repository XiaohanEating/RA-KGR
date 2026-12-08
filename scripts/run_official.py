"""在不修改官方源码的前提下运行 SubgraphRAG 的入口脚本。

运行环境修正见 src/rakgr/runtime.py。入口脚本以自身所在目录为相对路径根目录，
并从该目录导入 src 包，因此启动器先切换工作目录并把它加入模块搜索路径。

用法（在 SubgraphRAG-main/retrieve 或 SubgraphRAG-main/reason 下运行）：
    python <本项目>/scripts/run_official.py <入口脚本> [入口脚本自身的参数]
"""
import os
import runpy
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from rakgr.resources import enter  # noqa: E402
from rakgr.runtime import configure  # noqa: E402

configure()

if __name__ == '__main__':
    entry = os.path.abspath(sys.argv[1])
    enter(f'run_official {os.path.basename(entry)}', gpu_budget_gb=6.)
    entry_dir = os.path.dirname(entry)
    os.chdir(entry_dir)
    sys.path.insert(0, entry_dir)
    # 设置 RA_KGR_EMB_STORE=1 时，官方数据集从全局嵌入表取向量。官方包 src 只有在
    # 入口所在目录加入搜索路径之后才能导入，所以放在这里。
    if os.environ.get('RA_KGR_EMB_STORE') == '1':
        from rakgr.retrieval.store_dataset import enable_store

        enable_store()
    sys.argv = [entry] + sys.argv[2:]
    runpy.run_path(entry, run_name='__main__')
