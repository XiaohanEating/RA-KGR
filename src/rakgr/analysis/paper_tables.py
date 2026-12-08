"""论文用表的独立重算：从第三阶段评价目录与诊断目录的原始文件取数，按论证角度整理成表。

一个角度一张表：主结果（K=100）、随 K 的变化、按跳数、部件消融、相容性分数的来源、验证集网格的稳健性、
预算变体、检索耗时、验证集上的选择。数字只从 report_long.csv、report_intervals.csv、
paired_bootstrap.csv、timing_summary.csv、selection.json、forms_best.csv、forms_all.csv 读出，不在别处另存。
输出到 results/paper/：每张表一个 CSV（UTF-8 带 BOM）和一个 booktabs 风格的 LaTeX 片段。
纯 CPU，不占显卡与互斥锁。

两个统计量的英文名：答案证据齐备问题占比记作 AES（answer-evidence sufficiency），
证据链完整问题占比记作 ECC（evidence-chain completeness）。

用法（任意目录）：python -m rakgr.analysis.paper_tables --root .
"""
import argparse
import csv
import json
import os

# 方法在论文里的名字，按消融表里的出场顺序
LABELS = {
    'rakgr': 'RA-KGR (ours)',
    'no_sibling': r'$-$ sibling support',
    'no_gate': r'$-$ chain-length risk',
    'no_package': r'$-$ chain packaging',
    'no_partner_score': r'$-$ partner-score multiplier',
    'with_indicator': r'$+$ indicator features',
    'successor_only': 'successor support only (Form A)',
    'sibling_only': 'sibling support only (Form H)',
    'table': 'transition-table compatibility',
    'cosine': 'cosine compatibility',
    'untrained': 'untrained compatibility',
}
ABLATION_ORDER = ['rakgr', 'no_sibling', 'no_gate', 'no_package', 'no_partner_score',
                  'with_indicator', 'successor_only', 'sibling_only', 'table', 'cosine', 'untrained']
# 部件消融只列选出的配置里的部件：主题指示函数只属于形式 A（验证集没有为两个数据集选中形式 A），
# 带上它是在选出的形式之外另加一个部件，读数放在验证集选择表（形式 A 那一行）里。
COMPONENTS = ['rakgr', 'no_sibling', 'no_gate', 'no_package', 'no_partner_score']
SOURCES = ['rakgr', 'table', 'cosine', 'untrained']
SOURCE_LABELS = {'rakgr': 'Learned (RA-KGR)', 'table': LABELS['table'], 'cosine': LABELS['cosine'],
                 'untrained': LABELS['untrained']}
DATASETS = {'webqsp': ('WebQSP', 1554), 'cwq': ('CWQ', 2831)}

LONG = {
    'aes': '答案证据齐备问题占比', 'ecc': '证据链完整问题占比',
    'ans': '答案实体召回率', 'tri': '最短路径三元组召回率', 'gpt': 'GPT 三元组召回率',
}
INTERVAL = {
    'aes': ('答案证据齐备问题占比的差', '答案证据齐备问题占比区间下限', '答案证据齐备问题占比区间上限'),
    'ecc': ('证据链完整问题占比的差', '证据链完整问题占比区间下限', '证据链完整问题占比区间上限'),
}
HOP_GROUPS = (('1', '1-hop'), ('2', '2-hop'), ('3+', '3-hop and more'))


def read_csv(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def read_long(path):
    """{(方法, K): {列名: 数值}}。"""
    table = {}
    for row in read_csv(path):
        key = (row['方法'], int(row['K']))
        table[key] = {name: float(value) for name, value in row.items()
                      if name not in ('方法', 'K') and value != ''}
    return table


def read_intervals(path):
    return {row['方法']: {name: float(value) for name, value in row.items() if name != '方法'}
            for row in read_csv(path)}


def read_paired(path):
    """{(方法, 跳数组): 行}。"""
    return {(row['方法'], row['跳数组']): row for row in read_csv(path)}


def read_timing(path):
    return read_csv(path)


def pct(value):
    return f'{100 * value:.2f}'


def official(value):
    return f'{100 * value:.1f}'


def interval_values(row, metric):
    """report_intervals.csv 一行里的差与 95% 区间下限、上限（占比，0 到 1）。"""
    return tuple(row[name] for name in INTERVAL[metric])


def paired_values(row, metric):
    """paired_bootstrap.csv 一行里的差与 95% 区间下限、上限（占比，0 到 1）。"""
    names = (('答案证据齐备问题占比的差', '齐备区间下限', '齐备区间上限') if metric == 'aes'
             else ('证据链完整问题占比的差', '区间下限', '区间上限'))
    return tuple(float(row[name]) for name in names)


def _delta_text(diff, low, high, braces):
    text = f'{100 * diff:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]'
    return text.replace('[', '{[').replace(']', ']}') if braces else text


def delta(row, metric, braces=True):
    """带 95% 自助区间的差（百分点）。"""
    return _delta_text(*interval_values(row, metric), braces=braces)


def paired_delta(row, metric, braces=True):
    """配对自助表里一行（某方法在某跳数组上）的差，带 95% 区间，单位百分点。"""
    return _delta_text(*paired_values(row, metric), braces=braces)


def qa_values(row):
    """问答对照配对表里一行：两种检索结果下的读数、差与 95% 区间（占比，0 到 1）。"""
    return tuple(float(row[name]) for name in ('base', 'rakgr', 'diff', 'lo', 'hi'))


def qa_delta(row, braces=True):
    """问答对照的差，带 95% 自助区间，单位百分点。"""
    _, _, diff, low, high = qa_values(row)
    return _delta_text(diff, low, high, braces)


# 问答对照的三个指标：(评价脚本, 指标列名, 论文里的名字)。原论文的 Hit 取自官方原版脚本，
# 其余指标取自修正版脚本（官方 reason/main.py 与两个脚本开头的说明）。
QA_METRICS = {'hit': ('官方原版', '命中率', 'Hit'), 'f1': ('修正版', 'F1', 'Macro-F1'),
              'hit1': ('修正版', '命中率', 'Hit@1')}
# 两种口径：只在两侧都有作答的题上配对；把缺答的题（被接口内容安全过滤拒答）按未命中计。
QA_SCOPE = '两边都有作答'
QA_SCOPE_FULL = '缺答按零计'
# 题目范围取「有路径的题」（主题实体到答案之间至少有一条边），与原论文的 WebQSP-sub、CWQ-sub 同口径
QA_POPULATION = '有路径'
QA_HOP_NAMES = {'无路径': 'no path', '3跳及以上': '3-hop and more'}


def qa_hop_name(group):
    return QA_HOP_NAMES.get(group, f"{group[:-1]}-hop" if group.endswith('跳') else group)


def qa_groups(qa):
    """按跳数拆开的组，按表里出现的顺序（qa_report 按跳数从小到大、无路径的题排在最后），每个组只取一次。"""
    return list(dict.fromkeys(group for (_, _, group, _) in qa if group not in ('全部', QA_POPULATION)))


def write(name, header, rows, caption, note, out_dir):
    """写出一张表的 CSV 与 LaTeX 片段。"""
    with open(os.path.join(out_dir, f'{name}.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    width = 'l' + 'c' * (len(header) - 1)
    lines = [r'\begin{table}[t]', r'\centering', r'\begin{tabular}{' + width + '}', r'\toprule',
             ' & '.join(header) + r' \\', r'\midrule']
    for row in rows:
        if len(row) == 1 and row[0].startswith(r'\addlinespace'):
            lines.append(row[0])  # 只加行距的命令，不带行尾
            continue
        lines.append(' & '.join(str(cell) for cell in row) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}',
              r'\caption{' + caption + '}', r'\label{tab:' + name + '}']
    if note:
        lines.append(r'\par\smallskip\footnotesize ' + note)
    lines.append(r'\end{table}')
    with open(os.path.join(out_dir, f'{name}.tex'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


class Source:
    """一个数据集的第三阶段原始文件。"""

    def __init__(self, root, dataset, suffix=''):
        self.dataset = dataset
        base = os.path.join(root, 'results', 'phase3', dataset + suffix)
        test = os.path.join(base, 'test')
        self.long = read_long(os.path.join(test, 'report_long.csv'))
        self.intervals = read_intervals(os.path.join(test, 'report_intervals.csv'))
        self.paired = read_paired(os.path.join(test, 'paired_bootstrap.csv'))
        with open(os.path.join(base, 'selection.json'), encoding='utf-8') as f:
            self.selection = json.load(f)
        timing_file = os.path.join(test, 'timing_summary.csv')
        self.timing = read_timing(timing_file) if os.path.exists(timing_file) else []
        diagnostics = os.path.join(root, 'results', 'phase3', 'diagnostics', dataset)
        self.forms_best = read_optional(os.path.join(diagnostics, 'forms_best.csv'))
        self.forms_all = read_optional(os.path.join(diagnostics, 'forms_all.csv'))
        self.qa = read_qa(root, dataset)
        self.gate = read_optional(os.path.join(test, 'gate_quality.csv'))
        # 问答结果与检索证据变化的逐题对照（rakgr.analysis.qa_alignment 的输出）；没跑过时是空表。
        reason = os.path.join(root, 'results', 'phase4', 'reason')
        self.alignment = read_optional(os.path.join(reason, f'qa_{dataset}_alignment.csv'))
        self.breadth = read_optional(os.path.join(reason, f'qa_{dataset}_breadth.csv'))
        self.alignment_hop = read_optional(os.path.join(reason, f'qa_{dataset}_alignment_by_hop.csv'))


def read_optional(path):
    return read_csv(path) if os.path.exists(path) else []


def read_qa(root, dataset):
    """问答对照的配对表（rakgr.analysis.qa_report 写出的 results/phase4/reason/qa_<数据集>_paired.csv）：
    {(评价脚本, 口径, 跳数组, 指标): 行}；没跑过时是空表。"""
    path = os.path.join(root, 'results', 'phase4', 'reason', f'qa_{dataset}_paired.csv')
    if not os.path.exists(path):
        return {}
    return {(row['评价脚本'], row['口径'], row['跳数组'], row['指标']): row for row in read_csv(path)}


VALIDATION_ORDER = ['base', 'rakgr', 'successor_only', 'no_gate', 'sibling_only', 'table', 'cosine',
                    'untrained']
VALIDATION_KEYS = {'aes': 'val_answer_served', 'ecc': 'val_chain_complete'}
FULL_VALIDATION = {'webqsp': 234, 'cwq': 2837}
RANGES = ('100', '300', '全部')
WEIGHTS = ('0.125', '0.25', '0.5', '1.0', '2.0', '4.0')


def validation_size(source):
    """验证集选择用了多少题：抽样运行记在 selection.json 里，否则是整个验证集。"""
    return source.selection.get('validation_sample', {}).get('size') or FULL_VALIDATION[source.dataset]


def oracle_best(source):
    """验证集网格里相容性取理想值（用参考标注代替学到的相容性分数）时答案证据齐备占比最高的一行。"""
    ideal = [row for row in source.forms_best if row['相容性来源'] == '理想']
    return max(ideal, key=lambda row: float(row['答案证据齐备'])) if ideal else None


def validation_values(source, metric='aes'):
    """{方法: 验证集上的占比}，另含理想相容性（oracle）。"""
    values = {method: source.selection[method][VALIDATION_KEYS[metric]]
              for method in VALIDATION_ORDER}
    best = oracle_best(source)
    if best:
        values['oracle'] = float(best[{'aes': '答案证据齐备', 'ecc': '全部'}[metric]])
    return values


def validation_grid(source, metric='aes'):
    """选出的形式与支持度在验证集网格（前驱范围 × 权重）上的占比，{(前驱范围, 权重): 占比}。"""
    config = source.selection['rakgr']
    support = '乘伙伴得分' if config.get('partner_score') else '不乘伙伴得分'
    rows = [row for row in source.forms_all if row['相容性来源'] == '模型·稠密'
            and row['支持度'] == support and row['形式'].split()[0] == config['form']]
    column = {'aes': '答案证据齐备', 'ecc': '全部'}[metric]
    return {(row['前驱范围'], row['权重']): float(row[column]) for row in rows}


def table_main(sources, out_dir):
    header = ['Dataset', 'Method', 'AES (\\%)', 'ECC (\\%)', 'Ans. recall (\\%)',
              'Triple recall (\\%)', 'GPT recall (\\%)']
    rows = []
    for dataset, (title, _) in DATASETS.items():
        source = sources[dataset]
        base, ours = source.long[('base', 100)], source.long[('rakgr', 100)]
        n = int(source.intervals['base']['问题数'])
        rows.append([f'\\multicolumn{{7}}{{l}}{{\\textit{{{title}}} ({n:,} questions, $K=100$)}}'])
        rows.append(['', 'SubgraphRAG', pct(base[LONG['aes']]), pct(base[LONG['ecc']]),
                     official(base[LONG['ans']]), official(base[LONG['tri']]), official(base[LONG['gpt']])])
        rows.append(['', 'RA-KGR (ours)', pct(ours[LONG['aes']]), pct(ours[LONG['ecc']]),
                     official(ours[LONG['ans']]), official(ours[LONG['tri']]), official(ours[LONG['gpt']])])
        interval = source.intervals['rakgr']
        rows.append(['', 'Difference', delta(interval, 'aes'), delta(interval, 'ecc'),
                     f"{100 * (ours[LONG['ans']] - base[LONG['ans']]):+.1f}",
                     f"{100 * (ours[LONG['tri']] - base[LONG['tri']]):+.1f}",
                     f"{100 * (ours[LONG['gpt']] - base[LONG['gpt']]):+.1f}"])
        rows.append([r'\addlinespace'])
    rows.pop()
    write('table_main', header, rows,
          'Retrieval results at $K=100$. AES: answer-evidence sufficiency; ECC: evidence-chain completeness. '
          'Differences are in percentage points with 95\\% paired bootstrap intervals over questions.',
          'The three recalls are recomputed by the official evaluation script of SubgraphRAG.', out_dir)


def table_by_k(sources, out_dir):
    header = ['Dataset', '$K$', 'AES difference', 'ECC difference', 'Ans. recall (base $\\to$ ours)',
              'Triple recall (base $\\to$ ours)', 'GPT recall (base $\\to$ ours)']
    rows = []
    for dataset, (title, _) in DATASETS.items():
        source = sources[dataset]
        for k in (50, 100, 200):
            base, ours = source.long[('base', k)], source.long[('rakgr', k)]
            aes = delta(source.intervals['rakgr'], 'aes') if k == 100 else \
                f"{100 * (ours[LONG['aes']] - base[LONG['aes']]):+.2f}"
            ecc = delta(source.intervals['rakgr'], 'ecc') if k == 100 else \
                f"{100 * (ours[LONG['ecc']] - base[LONG['ecc']]):+.2f}"
            pair = lambda key: f"{official(base[LONG[key]])} $\\to$ {official(ours[LONG[key]])}"  # noqa: E731
            rows.append([title if k == 50 else '', str(k), aes, ecc, pair('ans'), pair('tri'), pair('gpt')])
        rows.append([r'\addlinespace'])
    rows.pop()
    write('table_by_k', header, rows,
          'Gains of RA-KGR over SubgraphRAG at different retrieval budgets $K$. '
          'Intervals are shown at $K=100$; other budgets are point differences in percentage points.',
          '', out_dir)


def table_by_hop(sources, out_dir):
    header = ['Dataset', 'Questions', 'AES difference', 'ECC difference', 'Triple-recall difference']
    rows = []
    for dataset, (title, _) in DATASETS.items():
        paired = sources[dataset].paired
        for index, (group, label) in enumerate(HOP_GROUPS):
            if ('rakgr', group) not in paired:
                continue
            row = paired[('rakgr', group)]
            rows.append([title if index == 0 else '', f'{label} ({int(row["问题数"]):,})',
                         paired_delta(row, 'aes'), paired_delta(row, 'ecc'),
                         f"{100 * float(row['三元组召回率的差']):+.2f}"])
        rows.append([r'\addlinespace'])
    rows.pop()
    write('table_by_hop', header, rows,
          'Gains of RA-KGR over SubgraphRAG at $K=100$ by the number of hops of the shortest '
          'reasoning path, in percentage points with 95\\% paired bootstrap intervals over questions.',
          'The triple-recall difference is the point difference of the shortest-path triple recall.', out_dir)


def table_components(sources, out_dir):
    """部件消融：从 RA-KGR 里去掉一个部件，或加上指示特征。"""
    header = ['Variant', 'WebQSP: AES difference', 'WebQSP: ECC difference',
              'CWQ: AES difference', 'CWQ: ECC difference']
    rows = []
    for method in COMPONENTS:
        cells = [LABELS[method]]
        for dataset in DATASETS:
            interval = sources[dataset].intervals.get(method)
            cells += [delta(interval, 'aes'), delta(interval, 'ecc')] if interval else ['--', '--']
        rows.append(cells)
    write('table_components', header, rows,
          'Component ablations at $K=100$: difference from SubgraphRAG in percentage points with 95\\% '
          'paired bootstrap intervals. Each row removes one component of the configuration selected on the '
          'validation set; weights and the predecessor range stay as selected.',
          'Sibling support is part of the selected form on WebQSP only.', out_dir)


def table_compatibility(sources, out_dir):
    """相容性分数的来源：学到的分数对查表、余弦、不训练，另列验证集上的理想相容性上界。"""
    header = ['Compatibility', 'WebQSP: AES difference', 'WebQSP: ECC difference',
              'CWQ: AES difference', 'CWQ: ECC difference',
              'WebQSP: validation AES difference', 'CWQ: validation AES difference']
    rows = []
    for method in SOURCES:
        cells = [SOURCE_LABELS[method]]
        for dataset in DATASETS:
            interval = sources[dataset].intervals[method]
            cells += [delta(interval, 'aes'), delta(interval, 'ecc')]
        for dataset in DATASETS:
            values = validation_values(sources[dataset])
            cells.append(f"{100 * (values[method] - values['base']):+.2f}")
        rows.append(cells)
    cells = ['Oracle compatibility', '--', '--', '--', '--']
    for dataset in DATASETS:
        values = validation_values(sources[dataset])
        cells.append(f"{100 * (values['oracle'] - values['base']):+.2f}")
    rows.append(cells)
    write('table_compatibility', header, rows,
          'Where the compatibility scores come from. The first four columns are test-set differences from '
          'SubgraphRAG at $K=100$ in percentage points with 95\\% paired bootstrap intervals; the last two '
          'columns are validation-set differences of AES in percentage points. Each row uses the reranking '
          'form selected on the validation set for that compatibility. Oracle compatibility substitutes the '
          'reference labels for the learned scores and exists on the validation set only.', '', out_dir)


def table_qa(sources, out_dir):
    """第四阶段：读者固定、只换检索结果时的问答读数与配对差。"""
    header = ['Dataset', 'Metric', 'Questions', 'SubgraphRAG retrieval (\\%)', 'RA-KGR retrieval (\\%)',
              'Difference', 'Difference with unanswered as miss']
    rows, unanswered = [], []
    for dataset, (title, _) in DATASETS.items():
        qa = sources[dataset].qa
        one_side = set()  # 只在一侧有作答的题数（两个口径的题数之差）
        for index, (script, metric, name) in enumerate(QA_METRICS.values()):
            row = qa[(script, QA_SCOPE, QA_POPULATION, metric)]
            full = qa[(script, QA_SCOPE_FULL, QA_POPULATION, metric)]
            one_side.add(int(full['n']) - int(row['n']))
            base, rakgr, *_ = qa_values(row)
            rows.append([title if index == 0 else '', name, f'{int(row["n"]):,}', pct(base), pct(rakgr),
                         qa_delta(row), f'{qa_delta(full, braces=False)} ({int(full["n"]):,})'])
        if one_side - {0}:
            unanswered.append(f"{title}: {' or '.join(str(count) for count in sorted(one_side))}")
        rows.append([r'\addlinespace'])
    rows.pop()
    write('table_qa', header, rows,
          'Downstream question answering with a fixed reader (qwen-plus, same prompt and decoding parameters) on '
          'the two retrieval results at $K=100$. Hit follows the original evaluation script of SubgraphRAG; '
          'Macro-F1 and Hit@1 follow its corrected script. Questions are those whose topic entities reach an '
          'answer entity in the graph (the WebQSP-sub and CWQ-sub splits of SubgraphRAG). Levels and the first '
          'difference are paired over the questions answered on both sides; differences are in percentage points '
          'with 95\\% paired bootstrap intervals over questions.',
          'Questions with an answer on one side only are rejected by the content filter of the API; the last '
          'column counts them as misses on the side without an answer, with the number of questions in '
          'parentheses (' + ('; '.join(unanswered) if unanswered else 'none') + ' such questions).', out_dir)


def table_qa_by_hop(sources, out_dir):
    """第四阶段：问答读数的配对差按最短路径跳数拆开（只在两侧都有作答的题上配对）。"""
    header = ['Dataset', 'Questions', 'Hit difference', 'Macro-F1 difference']
    rows = []
    for dataset, (title, _) in DATASETS.items():
        qa = sources[dataset].qa
        for index, group in enumerate(qa_groups(qa)):
            hit = qa[('官方原版', QA_SCOPE, group, '命中率')]
            f1 = qa[('修正版', QA_SCOPE, group, 'F1')]
            rows.append([title if index == 0 else '', f'{qa_hop_name(group)} ({int(hit["n"]):,})',
                         qa_delta(hit), qa_delta(f1)])
        rows.append([r'\addlinespace'])
    rows.pop()
    write('table_qa_by_hop', header, rows,
          'Differences of downstream Hit and Macro-F1 between the two retrieval results, by the number of hops '
          'of the shortest reasoning path, in percentage points with 95\\% paired bootstrap intervals over questions.',
          '', out_dir)


ALIGNMENT_LABELS = {'答案证据：保持齐备': 'kept sufficient', '答案证据：救回': 'rescued',
                    '答案证据：破坏': 'broken', '答案证据：一直不齐备': 'insufficient on both sides',
                    '没有关键三元组': 'no reference path'}
ALIGNMENT_ORDER = ['答案证据：保持齐备', '答案证据：救回', '答案证据：破坏', '答案证据：一直不齐备', '没有关键三元组']
BREADTH_ORDER = ['关键三元组', '贴主题实体', '实体数']
BREADTH_LABELS = {'关键三元组': 'reference triples', '贴主题实体': 'triples touching a topic entity',
                  '实体数': 'distinct entities'}
CHANGE_ORDER = ['更少', '不变', '更多']
CHANGE_LABELS = {'更少': 'fewer', '不变': 'unchanged', '更多': 'more'}
HOP_LABELS = {'1跳': '1-hop', '2跳': '2-hop', '3跳及以上': '3-hop and more'}
QA_INTERVAL = ('差', '区间下限', '区间上限')


def _qa_cells(row, names=('命中率', 'F1'), braces=True):
    """逐题对照表的一行里各指标的差与 95% 区间（占比换成百分点）。"""
    return [_delta_text(*(float(row[f'{name}{suffix}']) for suffix in QA_INTERVAL), braces=braces) for name in names]


def table_qa_alignment(sources, out_dir):
    """第四阶段：下游答案的变化落在证据发生变化的题上——按证据变化分类的问答读数与差。"""
    header = ['Dataset', 'Evidence change', 'Questions', 'Hit: SubgraphRAG retrieval (\\%)',
              'Hit: RA-KGR retrieval (\\%)', 'Hit difference', 'Macro-F1: SubgraphRAG retrieval (\\%)',
              'Macro-F1: RA-KGR retrieval (\\%)', 'Macro-F1 difference']
    rows = []
    for dataset, (title, _) in DATASETS.items():
        found = {row['证据变化']: row for row in sources[dataset].alignment}
        for index, key in enumerate(ALIGNMENT_ORDER):
            if key not in found:
                continue
            row = found[key]
            cells = [title if index == 0 else '', ALIGNMENT_LABELS[key], row['题数']]
            for name in ('命中率', 'F1'):
                cells += [pct(float(row[f'{name}·基础排序'])), pct(float(row[f'{name}·RA-KGR'])),
                          _delta_text(*(float(row[column]) for column in
                                        (f'{name}差', f'{name}区间下限', f'{name}区间上限')), braces=True)]
            rows.append(cells)
        rows.append([r'\addlinespace'])
    rows.pop()
    write('table_qa_alignment', header, rows,
          'Downstream Hit and Macro-F1 by how the answer evidence of a question changes between the two retrieval '
          'results at $K=100$: kept sufficient (sufficient under both), rescued (insufficient under SubgraphRAG and '
          'sufficient under RA-KGR), broken (the reverse), insufficient under both, and questions without a '
          'reference path. Differences are in percentage points with 95\\% paired bootstrap intervals over the '
          'questions answered on both sides.', '', out_dir)


def table_qa_breadth(sources, out_dir):
    """第四阶段：证据不变（两侧都齐备）的题上，下游答案跟着上下文里参考证据的多少走；
    贴主题实体的条数、不同实体的个数用同样的分法作对照。"""
    header = ['Dataset', 'Change in the context', 'Questions', 'Hit difference', 'Macro-F1 difference']
    rows = []
    for dataset, (title, _) in DATASETS.items():
        found = {(row['变化特征'], row['变化方向']): row for row in sources[dataset].breadth}
        index = 0
        for feature in BREADTH_ORDER:
            for direction in CHANGE_ORDER:
                if (feature, direction) not in found:
                    continue
                row = found[(feature, direction)]
                rows.append([title if index == 0 else '', f'{BREADTH_LABELS[feature]}: {CHANGE_LABELS[direction]}',
                             row['题数'], *_qa_cells(row)])
                index += 1
        rows.append([r'\addlinespace'])
    rows.pop()
    write('table_qa_breadth', header, rows,
          'Downstream differences between the two retrieval results on the questions whose answer evidence is '
          'sufficient under both, by how the 100 triples given to the reader change: the number of reference '
          'triples (the triples on the shortest reasoning paths), the number of triples touching a topic entity, '
          'and the number of distinct entities. Differences are in percentage points with 95\\% paired bootstrap '
          'intervals over questions.', '', out_dir)


def table_qa_alignment_hop(sources, out_dir):
    """第四阶段：各跳数组里按证据变化分类，用来看长链题上增益与代价的来源。"""
    header = ['Dataset', 'Shortest path', 'Evidence change', 'Questions', 'Hit difference', 'Macro-F1 difference']
    rows = []
    for dataset, (title, _) in DATASETS.items():
        found = {(row['跳数组'], row['证据变化']): row for row in sources[dataset].alignment_hop}
        index = 0
        for hop in HOP_LABELS:
            for key in ALIGNMENT_ORDER[:4]:
                if (hop, key) not in found:
                    continue
                row = found[(hop, key)]
                rows.append([title if index == 0 else '', HOP_LABELS[hop], ALIGNMENT_LABELS[key], row['题数'],
                             *_qa_cells(row)])
                index += 1
        rows.append([r'\addlinespace'])
    rows.pop()
    write('table_qa_alignment_hop', header, rows,
          'Downstream Hit and Macro-F1 differences by how the answer evidence changes, within each number of hops '
          'of the shortest reasoning path, in percentage points with 95\\% paired bootstrap intervals over the '
          'questions answered on both sides.', '', out_dir)


def table_risk(sources, out_dir, root):
    """风险估计的质量：链长风险（最短推理链需要两跳及以上的概率）的判别力与校准。"""
    from rakgr.analysis import gate_quality as gq

    header = ['Split', 'Questions', 'Two hops or more', 'AUC', r'AUC 95\% interval', 'Brier score',
              r'Calibration: estimated $\to$ observed']
    splits = [(f'{title} test', source.gate) for dataset, (title, _) in DATASETS.items()
              if (source := sources[dataset]).gate]
    validation = gq.validation_frame(root, 'webqsp')
    if not validation.empty:
        splits.append(('WebQSP validation', validation))
    rows = []
    for name, frame in splits:
        summary = gq.summarize(frame if hasattr(frame, 'columns') else gq.frame_of(frame))
        pairs = ', '.join(rf"{row['链长风险']:.2f} $\to$ {row['两跳及以上占比']:.2f}"
                          for row in summary['校准'])
        rows.append([name, f"{summary['题数']:,}", f"{summary['两跳及以上']:,}", f"{summary['auc']:.3f}",
                     f"[{summary['auc区间'][0]:.3f}, {summary['auc区间'][1]:.3f}]",
                     f"{summary['布里尔分数']:.3f}", pairs])
    write('table_risk', header, rows,
          'Quality of the chain-length risk, the estimated probability that the shortest reasoning path of a '
          'question needs two hops or more. AUC compares questions with two hops or more against one-hop '
          'questions; its interval resamples questions 1000 times. Calibration sorts questions by the estimated '
          'risk, splits them into five equal bins, and lists the mean estimated risk against the observed share '
          'of questions with two hops or more. Questions without a path from the topic entity to the answer are '
          'left out.', '', out_dir)


def table_grid(sources, out_dir):
    """稳健性：选出的形式与支持度在整个验证集网格（前驱范围 × 权重）上的读数范围。"""
    header = ['Dataset', 'Metric', 'SubgraphRAG (\\%)', 'Lowest difference', 'Highest difference',
              'Cells above SubgraphRAG', 'Selected difference']
    rows = []
    for dataset, (title, _) in DATASETS.items():
        source = sources[dataset]
        for metric, name in (('aes', 'AES'), ('ecc', 'ECC')):
            base = validation_values(source, metric)['base']
            gains = [100 * (value - base) for value in validation_grid(source, metric).values()]
            selected = source.selection['rakgr'][VALIDATION_KEYS[metric]]
            rows.append([title if metric == 'aes' else '', name, pct(base), f'{min(gains):+.2f}',
                         f'{max(gains):+.2f}', f'{sum(gain > 0 for gain in gains)} of {len(gains)}',
                         f"{100 * (selected - base):+.2f}"])
    write('table_grid', header, rows,
          'Validation readings of the selected form and support over the whole grid of predecessor range '
          '(top 100, top 300, all candidates) and weight $\\lambda \\in \\{0.125, 0.25, 0.5, 1, 2, 4\\}$: '
          'differences from SubgraphRAG in percentage points. The last column is the cell selected on the '
          'validation set.', '', out_dir)


def table_budget(sources, budget, out_dir):
    header = ['Setting', 'Predecessor range', 'AES difference', 'ECC difference',
              'Ans. recall (\\%)', 'Triple recall (\\%)', 'GPT recall (\\%)', 'Rerank time (ms)']
    base = sources['webqsp'].long[('base', 100)]
    timing = {row['前驱范围']: row for row in sources['webqsp'].timing}
    rows = []
    for label, source, timing_row in (('Unconstrained', sources['webqsp'], timing['选出的前驱范围']),
                                      ('Budget', budget, timing['前驱范围 100'])):
        ours, interval = source.long[('rakgr', 100)], source.intervals['rakgr']
        anchors = 'all candidates' if label == 'Unconstrained' else 'top 100'
        rows.append([label, anchors, delta(interval, 'aes'), delta(interval, 'ecc'),
                     official(ours[LONG['ans']]), official(ours[LONG['tri']]), official(ours[LONG['gpt']]),
                     f"{float(timing_row['重排序均值']):.0f}"])
    rows.append(['SubgraphRAG', '--', '0.00', '0.00', official(base[LONG['ans']]),
                 official(base[LONG['tri']]), official(base[LONG['gpt']]), '0'])
    write('table_budget', header, rows,
          'RA-KGR on WebQSP with and without a predecessor-range budget at $K=100$. The budget setting scores '
          'adjacent pairs whose predecessor ranks within the top 100. Rerank time is the mean additional latency '
          'per question on an RTX 3050.', '', out_dir)


def table_timing(sources, out_dir):
    header = ['Dataset', 'Predecessor range', 'Questions', 'Retriever (ms)', 'Rerank mean (ms)',
              'Rerank median (ms)', 'Rerank p95 (ms)', 'Total mean (ms)', 'Total / retriever']
    rows = []
    names = {'选出的前驱范围': 'selected by validation', '前驱范围 100': 'top 100'}
    for dataset, (title, _) in DATASETS.items():
        for index, row in enumerate(sources[dataset].timing):
            rows.append([title if index == 0 else '', names.get(row['前驱范围'], row['前驱范围']),
                         row['题数'], f"{float(row['基础均值']):.1f}", f"{float(row['重排序均值']):.1f}",
                         f"{float(row['重排序中位数']):.1f}", f"{float(row['重排序95分位']):.1f}",
                         f"{float(row['合计均值']):.1f}", f"{float(row['重排序与基础之比']):.1f}$\\times$"])
    write('table_timing', header, rows,
          'Per-question retrieval latency on an RTX 3050, measured every 16 test questions with the '
          'configuration selected on the validation set.', '', out_dir)


def form_text(config):
    form = config.get('form')
    return {'Q': 'Q', 'P': 'P', 'G': 'G', 'C': 'C', 'A': 'A', 'H': 'H'}.get(form, form)


def table_validation(sources, out_dir):
    header = ['Dataset', 'Method', 'Form', 'Multiplies partner score', 'Predecessor range',
              r'Weight $\lambda$', 'AES (\\%)', 'AES rescued', 'AES broken', 'ECC (\\%)']
    rows = []
    for dataset, (title, _) in DATASETS.items():
        selection = sources[dataset].selection
        n = validation_size(sources[dataset])
        rows.append([f'\\multicolumn{{10}}{{l}}{{\\textit{{{title}}} (validation, {n} questions)}}'])
        rows.append(['', 'SubgraphRAG', '--', '--', '--', '--', pct(selection['base']['val_answer_served']),
                     '--', '--', pct(selection['base']['val_chain_complete'])])
        for method in VALIDATION_ORDER[1:]:
            config = selection[method]
            anchors = config.get('anchors')
            rows.append(['', LABELS[method], form_text(config), 'yes' if config.get('partner_score') else 'no',
                         'all' if anchors is None else f'top {anchors}', f"{config['lam']:g}",
                         pct(config['val_answer_served']), config['answer_rescued'], config['answer_broken'],
                         pct(config['val_chain_complete'])])
        best = oracle_best(sources[dataset])
        if best:
            rows.append(['', 'Oracle compatibility', form_text({'form': best['形式'][0]}),
                         'yes' if best['支持度'] == '乘伙伴得分' else 'no',
                         'all' if best['前驱范围'] == '全部' else f"top {best['前驱范围']}",
                         f"{float(best['权重']):g}", pct(float(best['答案证据齐备'])), '--', '--',
                         pct(float(best['全部']))])
        rows.append([r'\addlinespace'])
    rows.pop()
    write('table_validation', header, rows,
          'Configurations selected on the validation set and their validation readings. Forms: A successor '
          'support; C bidirectional support; G form C plus sibling support weighted by the chain-length risk; '
          'H sibling support only; P form C plus chain packaging; Q form G plus chain packaging. '
          'Oracle compatibility substitutes the reference labels for the learned compatibility scores.',
          '', out_dir)


def main():
    parser = argparse.ArgumentParser(description='论文用表的独立重算')
    parser.add_argument('--root', default='.')
    parser.add_argument('--out', help='默认 <root>/results/paper')
    args = parser.parse_args()
    out_dir = args.out or os.path.join(args.root, 'results', 'paper')
    os.makedirs(out_dir, exist_ok=True)
    sources = {dataset: Source(args.root, dataset) for dataset in DATASETS}
    budget = Source(args.root, 'webqsp', '_a100')
    table_main(sources, out_dir)
    table_by_k(sources, out_dir)
    table_by_hop(sources, out_dir)
    table_components(sources, out_dir)
    table_compatibility(sources, out_dir)
    table_grid(sources, out_dir)
    table_budget(sources, budget, out_dir)
    table_timing(sources, out_dir)
    table_validation(sources, out_dir)
    written = 9
    if all(sources[dataset].gate for dataset in DATASETS):
        table_risk(sources, out_dir, args.root)
        written += 1
    if all(sources[dataset].qa for dataset in DATASETS):
        table_qa(sources, out_dir)
        table_qa_by_hop(sources, out_dir)
        written += 2
        if all(sources[dataset].alignment for dataset in DATASETS):
            table_qa_alignment(sources, out_dir)
            written += 1
            if all(sources[dataset].breadth for dataset in DATASETS):
                table_qa_breadth(sources, out_dir)
                written += 1
            if all(sources[dataset].alignment_hop for dataset in DATASETS):
                table_qa_alignment_hop(sources, out_dir)
                written += 1
    print(f'写出 {written} 张表到 {out_dir}')


if __name__ == '__main__':
    main()
