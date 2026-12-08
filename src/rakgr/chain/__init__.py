"""证据链检索（RA-KGR）的主模型与评价流程。

模块一：证据链相容性 c_θ(q, t1, t2) 与链长风险 g_ψ(q)；模块二：风险感知重排序。
设计见 docs/phase3-design.md。所有运行都以 SubgraphRAG 的 retrieve 目录为工作目录。
"""
