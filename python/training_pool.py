import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

class BatchedTensors(torch.utils.data.TensorDataset):
    def __getitems__(self, indices):
        # DataLoader already sampled a batch: gather each column once rather
        # than creating one Python tuple per row and stacking it again.
        index = torch.as_tensor(indices, dtype=torch.long)
        return tuple(t.index_select(0, index) for t in self.tensors)


def tensor_loader(*tensors, batch_size, shuffle=False, generator=None):
    return torch.utils.data.DataLoader(BatchedTensors(*tensors), batch_size=batch_size,
                                       shuffle=shuffle, generator=generator, collate_fn=tuple)


# Per fold/worker, in addition to the model, optimizer and validation tensors.
MAX_RESIDENT_XY_BYTES = 64 * 1024**2


class ResidentXYBatches:
    def __init__(self, inputs, targets, device, batch_size):
        self.inputs, self.targets = inputs.to(device), targets.to(device)
        self.batch_size = batch_size
        # Same DataLoader RNG and row order as the host path, but transfer
        # the permutation once per epoch, not two feature/label tensors per step.
        self.order = torch.utils.data.DataLoader(range(len(inputs)), batch_size=len(inputs),
                                                  shuffle=True, collate_fn=torch.as_tensor)

    def __iter__(self):
        for order in self.order:
            for index in order.to(self.inputs.device).split(self.batch_size):
                yield self.inputs.index_select(0, index), self.targets.index_select(0, index)


def xy_training_batches(inputs, targets, device, batch_size):
    if device.type == 'mps' and inputs.nbytes + targets.nbytes <= MAX_RESIDENT_XY_BYTES:
        try:
            return ResidentXYBatches(inputs, targets, device, batch_size)
        except RuntimeError as error:
            if not isinstance(error, torch.OutOfMemoryError) and 'out of memory' not in str(error).lower():
                raise
    return tensor_loader(inputs, targets, batch_size=batch_size, shuffle=True)


# Concurrent Metal processes contend for the same GPU command buffers.
DEFAULT_MPS_TRAINING_WORKERS = 2
MAX_PARALLEL_TRAINING_JOBS = 10
_worker_data = None


def training_workers(device, jobs):
    if device.type == "mps":
        try:
            limit = int(os.environ.get("MONLEARNER_MPS_WORKERS", DEFAULT_MPS_TRAINING_WORKERS))
        except ValueError:
            limit = DEFAULT_MPS_TRAINING_WORKERS
        if limit < 1:
            limit = DEFAULT_MPS_TRAINING_WORKERS
        return min(jobs, limit, MAX_PARALLEL_TRAINING_JOBS, os.cpu_count() or 1)
    return min(jobs, 1)


def _initialize_worker(snapshot, threads):
    global _worker_data
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    _worker_data = torch.load(snapshot, map_location="cpu", weights_only=True, mmap=True)


def _run_job(train, job):
    return train(_worker_data, *job)


def parallel_training(data, train, jobs, workers):
    threads = min(4, max(1, (os.cpu_count() or 1) // workers))
    with TemporaryDirectory(prefix="monlearner-training-") as directory:
        snapshot = Path(directory) / "inputs.pt"
        torch.save(data, snapshot)
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(snapshot, threads),
        )
        try:
            futures = [pool.submit(_run_job, train, job) for job in jobs]
            for future in as_completed(futures):
                yield future.result()
        except BaseException:
            processes = list((getattr(pool, "_processes", None) or {}).values())
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=1.5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=1.0)
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
