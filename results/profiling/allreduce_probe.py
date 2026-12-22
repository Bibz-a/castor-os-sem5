
import os, sys, json, time, torch, torch.distributed as dist
cuda = torch.cuda.is_available() and os.environ.get('CASTOR_DEV', 'cuda') == 'cuda'
dist.init_process_group('nccl' if cuda else 'gloo'); rank = dist.get_rank()
if cuda: torch.cuda.set_device(rank)
dev = torch.device('cuda', rank) if cuda else torch.device('cpu'); res = []
for mb in ([1, 4, 16] if not cuda else [1, 4, 16, 64, 256]):
    x = torch.randn(int(mb * 2 ** 20 / 4), device=dev)
    for _ in range(3): dist.all_reduce(x)
    if cuda: torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(10): dist.all_reduce(x)
    if cuda: torch.cuda.synchronize()
    res.append((mb, (time.perf_counter() - t) / 10))
if rank == 0: print(json.dumps(dict(allreduce=res)))
