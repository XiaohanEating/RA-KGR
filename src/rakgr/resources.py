"""本机资源保护：显存分配上限、重任务互斥、资源读数与等待。

三层保护各自独立成立，任何一层失手都有下一层兜底：
① 显存上限：进程启动时给 PyTorch 的缓存分配器设上限，超出的分配直接报显存不足，
   而不是让显卡驱动把显存溢出到系统内存（溢出会让整机卡死）。
② 内存保护线：每个问题处理之前读一次可用内存与空闲显存，低于保护线就等待。
③ 重任务互斥：同一时间只允许一个重任务（加载模型、占用显卡或大内存）运行，
   后来的任务发现已有任务在跑就拒绝启动。
任务在处理某个问题中途内存失控的情况由 rakgr.watch 结束进程。
"""
import atexit
import ctypes
import json
import os
import sys
import tempfile
import time

import psutil

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCK_PATH = os.path.join(PROJECT_ROOT, 'logs', 'heavy.lock')


class Busy(RuntimeError):
    """已有重任务在运行。"""


def _read_lock():
    """锁文件内容。文件不存在返回 None；内容读不出来时抛出 ValueError。"""
    if not os.path.exists(LOCK_PATH):
        return None
    with open(LOCK_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def _alive(record):
    """持锁进程是否仍在运行。进程号被别的进程复用（创建时间不同）视为已退出。"""
    try:
        process = psutil.Process(int(record['pid']))
        if abs(process.create_time() - record['created']) > 0.5:
            return False
        return True
    except psutil.NoSuchProcess:
        return False
    except (psutil.AccessDenied, KeyError, TypeError, ValueError):
        # 查不到创建时间时按「仍在运行」处理，宁可拒绝启动。
        return True


def acquire(label):
    """取得重任务锁，已有任务在运行时抛出 Busy。进程正常退出时自动释放；被强行
    结束时锁文件留下，下一个任务发现持锁进程已不存在就接管。"""
    record = _read_lock()
    if record is None:
        pass
    elif _alive(record):
        command = ''
        try:
            command = ' '.join(psutil.Process(int(record['pid'])).cmdline())[:200]
        except psutil.Error:
            pass
        raise Busy(f'已有重任务在运行（进程 {record.get("pid")}，{command}）')
    os.makedirs(os.path.dirname(LOCK_PATH), exist_ok=True)
    own = {'pid': os.getpid(), 'created': psutil.Process().create_time(), 'label': label,
           'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    # 先写临时文件再原子替换，别的进程不会读到写了一半的锁。
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(LOCK_PATH), prefix='heavy.', suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(own, f, ensure_ascii=False)
    os.replace(tmp, LOCK_PATH)
    atexit.register(release, own)
    return own


def release(record):
    try:
        current = _read_lock()
    except (OSError, ValueError):
        return
    if current is not None and current.get('pid') == record['pid'] \
            and current.get('created') == record['created']:
        os.remove(LOCK_PATH)


def enter(label, gpu_budget_gb=None, log=print):
    """重任务启动：取得互斥锁，给定预算时同时设显存上限。已有重任务在运行时退出
    （退出码 3）；设置环境变量 RA_KGR_WAIT_LOCK=1 时改为排队等待，锁一释放就接着启动。"""
    waited = time.time()
    while True:
        try:
            record = acquire(label)
            break
        except Busy as e:
            if os.environ.get('RA_KGR_WAIT_LOCK') != '1':
                log(f'拒绝启动：{e}')
                sys.exit(3)
            if time.time() - waited >= 600:
                log(f'排队等待重任务锁：{e}')
                waited = time.time()
            time.sleep(30)
        except ValueError as e:
            log(f'拒绝启动：{e}')
            sys.exit(3)
    if gpu_budget_gb:
        log(f'显存分配上限 {cap_gpu_memory(gpu_budget_gb):.1f}GB')
    log(f'取得重任务锁（进程 {record["pid"]}，{record["started"]}）')


def cap_gpu_memory(budget_gb, margin_gb=0.5):
    """给本进程的显存分配设上限：取预算与「当前空闲显存减余量」中较小者，返回上限（GB）。
    之后超出上限的分配抛出 torch.cuda.OutOfMemoryError，由调用方处理，不会溢出到内存。"""
    import torch

    free_gb, total_gb = (v / 2 ** 30 for v in torch.cuda.mem_get_info())
    limit_gb = max(min(budget_gb, free_gb - margin_gb), 0.25)
    torch.cuda.set_per_process_memory_fraction(limit_gb / total_gb, 0)
    return limit_gb


def process_memory_gb(pid=None):
    """(工作集, 峰值工作集, 私有提交) 三项内存，单位 GB。"""
    info = psutil.Process(pid).memory_info()
    return info.rss / 2 ** 30, info.peak_wset / 2 ** 30, info.private / 2 ** 30


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ('dwLength', ctypes.c_ulong),
        ('dwMemoryLoad', ctypes.c_ulong),
        ('ullTotalPhys', ctypes.c_ulonglong),
        ('ullAvailPhys', ctypes.c_ulonglong),
        ('ullTotalPageFile', ctypes.c_ulonglong),
        ('ullAvailPageFile', ctypes.c_ulonglong),
        ('ullTotalVirtual', ctypes.c_ulonglong),
        ('ullAvailVirtual', ctypes.c_ulonglong),
        ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
    ]


def available_ram_gb():
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullAvailPhys / 2 ** 30


def gpu_free_gb():
    import torch

    free, _ = torch.cuda.mem_get_info()
    return free / 2 ** 30


def nvidia_free_gb():
    """显卡驱动报告的空闲显存（GB），查询失败返回 0。"""
    import subprocess

    query = subprocess.run(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        capture_output=True, text=True)
    try:
        return float(query.stdout.strip().splitlines()[0]) / 1024
    except (IndexError, ValueError):
        return 0.


def wait_for_resources(min_ram_gb, min_gpu_gb, log=None, poll_seconds=30):
    """可用内存或显存低于保护线时等待，返回实际可用的 (内存, 显存)。
    torch 的显存读数低于保护线时再用显卡驱动的读数复核一次，取两者中较大的。"""
    write = log or (lambda message: print(message, flush=True))
    while True:
        ram_gb = available_ram_gb()
        gpu_gb = gpu_free_gb()
        if gpu_gb < min_gpu_gb:
            gpu_gb = max(gpu_gb, nvidia_free_gb())
        if ram_gb >= min_ram_gb and gpu_gb >= min_gpu_gb:
            return ram_gb, gpu_gb
        write(f'资源低于保护线（可用内存 {ram_gb:.1f}GB / 显存 {gpu_gb:.1f}GB），'
              f'等待 {poll_seconds} 秒')
        time.sleep(poll_seconds)


if __name__ == '__main__':
    # 资源读数自检：python -m rakgr.resources（不占用显卡运算，只读数）。
    import subprocess

    import torch

    print(f'进程 {os.getpid()}，会话 {os.environ.get("SESSIONNAME")!r}')
    print(f'可用内存 {available_ram_gb():.2f}GB，工作集 {process_memory_gb()[0]:.2f}GB')
    free, total = torch.cuda.mem_get_info()
    print(f'torch 读数：空闲 {free / 2 ** 30:.2f}GB，总量 {total / 2 ** 30:.2f}GB')
    query = subprocess.run(
        ['nvidia-smi', '--query-gpu=memory.free,memory.used,memory.total',
         '--format=csv,noheader'], capture_output=True, text=True)
    print(f'nvidia-smi 读数（空闲, 已用, 总量）：{query.stdout.strip()}')
    try:
        print(f'重任务锁：{_read_lock()}')
    except (OSError, ValueError) as e:
        print(f'重任务锁：读取失败 {e!r}')
