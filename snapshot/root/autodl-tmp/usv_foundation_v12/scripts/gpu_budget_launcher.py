"""Run one learner under a CUDA allocator cap; safe for spawned CPU workers."""
import runpy


if __name__ == '__main__':
    import torch
    torch.cuda.set_per_process_memory_fraction(.12,0)
    runpy.run_module('control.train',run_name='__main__')
