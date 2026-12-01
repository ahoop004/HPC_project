#!/usr/bin/env python3
"""Report node resources, check a running Ray allocation, and measure object transfers."""
import argparse
from collections import defaultdict
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_tune_trials import REPO, atomic_json, cluster_nodes, current_revision, visible_resources

MIB = 1024**2
TRANSFER_SIZES = (1024, MIB, 16 * MIB, 64 * MIB, 256 * MIB)


def command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def readable(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def number(path):
    value = readable(path)
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def cgroup_memory():
    """Find the tightest memory limit and current headroom among cgroup ancestors."""
    mounts = (Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup/memory"))
    limits, headroom = [], []
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        root, names = ((mounts[1], ("memory.limit_in_bytes", "memory.usage_in_bytes")) if controllers
                       else (mounts[0], ("memory.max", "memory.current")))
        path = root / relative.lstrip("/")
        # Some container cgroup namespaces report their own mount as /.
        for location in (path, *path.parents):
            if location != root and root not in location.parents:
                break
            limit, used = (number(location / name) for name in names)
            if limit and limit < 2**60:
                limits.append(limit)
                if used is not None:
                    headroom.append(max(0, limit - used))
    return min(limits, default=None), min(headroom, default=None)


def memory_layout(*, physical, available, shm, cpus, slurm, environment=os.environ,
                  cgroup_limit=None, cgroup_free=None, ray=True):
    scheduled = int(environment.get("SLURM_MEM_PER_NODE") or 0) if slurm else 0
    if slurm and not scheduled:
        scheduled = int(environment.get("SLURM_MEM_PER_CPU") or 0) * cpus
    if slurm and not scheduled and cgroup_limit is None and environment.get("SLURM_MEM_PER_NODE") != "0":
        raise ValueError("Cannot establish job memory limit. Request --mem or --mem-per-cpu.")
    limit = min(v for v in (physical, scheduled * MIB or None, cgroup_limit) if v is not None)
    free = min(v for v in (limit, available, cgroup_free) if v is not None)
    if not ray:
        if shm < 128 * MIB or free < 512 * MIB:
            raise ValueError(f"Insufficient shared or application memory: shm={shm}, free={free}")
        return dict(allocated_bytes=limit, available_bytes=free, shm_available_bytes=shm,
                    slurm_memory_bytes=scheduled * MIB or None, cgroup_limit_bytes=cgroup_limit,
                    object_store_bytes=0, application_bytes=free)
    reserve = max(512 * MIB, limit // 10, int(environment.get("MARL_RAY_SYSTEM_MIB", "0")) * MIB)
    store = int(environment.get("MARL_RAY_OBJECT_MIB", "0")) * MIB
    if not store:
        store = min(2048 * MIB, limit // 4, shm * 2 // 5)
    worker_memory = min(limit, free) - reserve - store
    if store < 80 * MIB or store > shm * 4 // 5 or shm - store < 128 * MIB or worker_memory < 512 * MIB:
        raise ValueError(f"Insufficient Ray memory: limit={limit}, available={free}, shm={shm}, "
                         f"object store={store}, Ray reserve={reserve}, application={worker_memory} bytes")
    return dict(allocated_bytes=limit, available_bytes=free, shm_available_bytes=shm,
                slurm_memory_bytes=scheduled * MIB or None, cgroup_limit_bytes=cgroup_limit,
                object_store_bytes=store, system_reserve_bytes=reserve, application_bytes=worker_memory)


def has_ray():
    from importlib.util import find_spec
    return find_spec("ray") is not None


def hardware(slurm=False, ray_limits=False):
    import psutil
    import torch
    from core.provenance import source_revision

    resources, affinity = visible_resources(slurm=slurm)
    placement = {}
    for line in command("env", "LC_ALL=C", "lscpu").splitlines():
        field, _, value = line.partition(":")
        placement[field.strip()] = value.strip()
    vm = psutil.virtual_memory()
    clock = psutil.cpu_freq()
    fs = os.statvfs("/dev/shm")
    shm = fs.f_bavail * fs.f_frsize
    cgroup_limit, cgroup_free = cgroup_memory()
    memory = dict(physical_bytes=vm.total, physical_available_bytes=vm.available,
                  shm_capacity_bytes=fs.f_blocks * fs.f_frsize, shm_available_bytes=shm,
                  cgroup_limit_bytes=cgroup_limit, cgroup_available_bytes=cgroup_free)
    if slurm or ray_limits:
        memory.update(memory_layout(physical=vm.total, available=vm.available, shm=shm, cpus=resources["cpu"],
                                    slurm=slurm, cgroup_limit=cgroup_limit, cgroup_free=cgroup_free, ray=ray_limits))
    smi = command("nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version", "--format=csv,noheader,nounits")
    physical_gpus = [dict(zip(("index", "uuid", "model", "memory_mib", "driver"), map(str.strip, row)))
                     for row in csv.reader(smi.splitlines()) if len(row) == 5]
    kernel_driver = command("cat", "/proc/driver/nvidia/version").partition("\n")[0] if resources["gpu"] else None
    gpus = []
    for index in range(resources["gpu"]):
        device = torch.cuda.get_device_properties(index)
        uuid = str(getattr(device, "uuid", ""))
        smi_device = next((gpu for gpu in physical_gpus if gpu["uuid"] == uuid or gpu["uuid"] == "GPU-" + uuid), {})
        gpus.append(dict(logical_index=index, uuid=uuid or None, model=device.name,
                         memory_bytes=device.total_memory, driver=smi_device.get("driver") or kernel_driver))
    try:
        links = {nic: {"speed_mbps": info.speed, "mtu": info.mtu, "up": info.isup}
                 for nic, info in psutil.net_if_stats().items()}
    except OSError:
        links = {nic.name: {"speed_mbps": number(nic / "speed"), "mtu": number(nic / "mtu"),
                            "state": readable(nic / "operstate")} for nic in Path("/sys/class/net").glob("*")}
    for nic, addrs in psutil.net_if_addrs().items():
        links.setdefault(nic, {})["addresses"] = [addr.address for addr in addrs
                                                  if addr.family in {socket.AF_INET, socket.AF_INET6}]
    rdma = {port.parent.parent.name + ":" + port.name:
            {key: readable(port / key) for key in ("rate", "state", "link_layer")}
            for port in Path("/sys/class/infiniband").glob("*/ports/*")}
    return dict(hostname=socket.gethostname(), allocation=resources, cpu_affinity=affinity,
                slurm={key: os.getenv(f"SLURM_{key}") for key in ("CLUSTER_NAME", "JOB_PARTITION", "JOB_ACCOUNT",
                       "JOB_QOS", "JOB_ID", "STEP_GPUS", "JOB_CPUS_PER_NODE")},
                cpu=dict(architecture=platform.machine(), manufacturer=placement.get("Vendor ID"),
                         model=placement.get("Model name"), physical_cores=psutil.cpu_count(logical=False),
                         logical_cpus=psutil.cpu_count(), clock_mhz=placement.get("CPU MHz") or (clock.current if clock else None),
                         min_mhz=placement.get("CPU min MHz"), max_mhz=placement.get("CPU max MHz"),
                         numa={k: v for k, v in placement.items() if k.startswith("NUMA")}),
                memory=memory, gpus=gpus, nvidia_inventory=physical_gpus,
                cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), cuda_runtime=torch.version.cuda,
                versions={"python": platform.python_version(), **{name: version(name) for name in
                          ("torch", "torchrl", "tensordict", "numpy", "numba", *(() if not has_ray() else ("ray",)))}},
                revision=source_revision(REPO, require_clean=slurm)["commit"], container_digest=os.getenv("MARL_CONTAINER_DIGEST"),
                runtime=os.getenv("MARL_RUNTIME", "native"), interfaces=links, interconnect=rdma)


def node_check(shared, digest, check_inputs, repo, gpu=False):
    import ray
    import torch

    sys.path.insert(0, str(Path(repo, "src")))
    from core.provenance import source_revision

    path = Path(shared)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path} is not consistent across nodes")
    for directory in (path.parent, Path(os.environ.get("MARL_SCRATCH", "/tmp")),
                      Path(os.environ.get("NUMBA_CACHE_DIR", "/tmp"))):
        directory.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=directory) as stream:
            stream.write(b"hpc-ppo")
            stream.flush()
    for input_path, expected_hash in check_inputs:
        with Path(input_path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                raise ValueError(f"Shared input differs: {input_path}")
    result = dict(hostname=socket.gethostname(), node_id=str(ray.get_runtime_context().get_node_id()),
                  versions=(platform.python_version(), ray.__version__, torch.__version__, version("torchrl")),
                  revision=source_revision(Path(repo), require_clean=bool(os.getenv("SLURM_JOB_ID")))["commit"],
                  container_digest=os.getenv("MARL_CONTAINER_DIGEST"),
                  cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)
    if gpu:
        devices = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
        if len(devices) != 1 or torch.cuda.device_count() != 1:
            raise ValueError(f"Expected one task-local CUDA device, got {devices}")
        device = torch.cuda.get_device_properties(0)
        if (torch.arange(8, device="cuda:0") ** 2).sum().item() != 140:
            raise ValueError("CUDA computation failed")
        result.update(gpu=devices[0], uuid=str(getattr(device, "uuid", "")),
                      visibility=os.getenv("CUDA_VISIBLE_DEVICES"), model=device.name)
    return result


def transfer_object(size, seed):
    import numpy as np
    import ray

    data = np.random.default_rng(seed).integers(0, 256, size, dtype=np.uint8)
    return [ray.put(data)], hashlib.sha256(data).hexdigest()


def verify_object(data):
    import ray

    return data.nbytes, hashlib.sha256(data).hexdigest(), str(ray.get_runtime_context().get_node_id())


def nccl_rank(rank, endpoint):
    from datetime import timedelta

    import ray
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(0)
    dist.init_process_group("nccl", init_method=endpoint, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60), device_id=torch.device("cuda:0"))
    try:
        checksum = torch.full((262144,), rank + 1, dtype=torch.float32, device="cuda:0")
        started = time.perf_counter()
        dist.all_reduce(checksum)
        torch.cuda.synchronize()
        if not (checksum == 3).all().item():
            raise ValueError("NCCL all-reduce returned incorrect contents")
        return {"rank": rank, "node": str(ray.get_runtime_context().get_node_id()),
                "gpu": str(torch.cuda.get_device_properties(0).uuid),
                "seconds": time.perf_counter() - started}
    finally:
        dist.destroy_process_group()


def validate(ray, output, *, repeats=0, check_inputs=(), homogeneous=False, nccl=False):
    from itertools import pairwise
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    output.mkdir(parents=True, exist_ok=True)
    cluster_nodes(ray)
    ready = time.time()
    nodes = sorted((n for n in ray.nodes() if n["Alive"]), key=lambda n: n["NodeID"])
    node_ids = [n["NodeID"] for n in nodes]
    affinity = {n: NodeAffinitySchedulingStrategy(node_id=n, soft=False) for n in node_ids}
    driver_identity = (platform.python_version(), ray.__version__, version("torch"), version("torchrl"))
    revision = current_revision()
    probes = [json.loads(path.read_text()) for path in output.glob("hardware_*.json")]
    by_host = {probe["hostname"].split(".")[0]: probe for probe in probes}
    if probes:
        if len(by_host) != len(nodes):
            raise ValueError("Ray node count differs from the Slurm hardware reports")
        for node in nodes:
            probe = by_host.get(node["NodeManagerHostname"].split(".")[0])
            if not probe or any(node["Resources"].get(resource, 0) != probe["memory"][key] for resource, key in
                         (("memory", "application_bytes"), ("object_store_memory", "object_store_bytes"))):
                raise ValueError(f"Ray memory resources differ from the Slurm probe on {node['NodeManagerHostname']}")
    cpu_task = ray.remote(num_cpus=1, max_retries=0)(node_check)
    inputs = []
    for filename in check_inputs:
        filename = Path(filename).resolve()
        with filename.open("rb") as stream:
            inputs.append((str(filename), hashlib.file_digest(stream, "sha256").hexdigest()))
    with tempfile.NamedTemporaryFile(dir=output) as challenge:
        payload = os.urandom(64)
        challenge.write(payload)
        challenge.flush()
        arguments = (challenge.name, hashlib.sha256(payload).hexdigest(), inputs, str(REPO))
        checks = ray.get([cpu_task.options(scheduling_strategy=affinity[n]).remote(*arguments)
                          for n in node_ids], timeout=120)
        for check, node in zip(checks, nodes, strict=True):
            probe = by_host.get(check["hostname"].split(".")[0])
            if (check["node_id"] != node["NodeID"] or tuple(check["versions"]) != driver_identity or
                    check["revision"] != revision or
                    check["container_digest"] != os.getenv("MARL_CONTAINER_DIGEST") or
                    (probe and check["cpu_affinity"] != probe["cpu_affinity"])):
                raise ValueError(f"Ray node identity or CPU affinity mismatch: {check}")
        # Submit all GPU tasks at once. A barrier holds each assigned device
        # until every task on its node has started, so no GPU can be reused.
        gpu_checks = []
        for node in nodes:
            n = node["NodeID"]
            count = int(node["Resources"].get("GPU", 0))
            if not count:
                continue
            with tempfile.TemporaryDirectory(dir=output) as barrier:
                def gpu_probe(*args):
                    result = node_check(*args, gpu=True)
                    (Path(barrier) / str(result["gpu"])).touch()
                    deadline = time.monotonic() + 90
                    while len(list(Path(barrier).iterdir())) < count:
                        if time.monotonic() > deadline:
                            raise RuntimeError("GPU placement barrier timed out")
                        time.sleep(.05)
                    return result

                probe = ray.remote(num_cpus=0, num_gpus=1, max_retries=0)(gpu_probe)
                placed = ray.get([probe.options(scheduling_strategy=affinity[n]).remote(*arguments)
                                  for _ in range(count)], timeout=120)
                if len({row["gpu"] for row in placed}) != count or any(row["node_id"] != n for row in placed):
                    raise ValueError(f"Unexpected GPU placement: {placed}")
                inventory = by_host.get(placed[0]["hostname"].split(".")[0], {}).get("gpus", [])
                expected_uuids = {str(gpu["uuid"]).removeprefix("GPU-") for gpu in inventory if gpu["uuid"]}
                actual_uuids = {row["uuid"].removeprefix("GPU-") for row in placed}
                if expected_uuids and expected_uuids != actual_uuids:
                    raise ValueError(f"Ray assigned GPU UUIDs {actual_uuids}, expected {expected_uuids}")
                gpu_checks.extend(placed)
    if homogeneous and len({row["model"] for row in gpu_checks}) > 1:
        raise ValueError("Primary scaling comparison requires a homogeneous GPU model")
    atomic_json(output / "cluster_validation.json", {"checks": checks, "gpu_checks": gpu_checks, "ray_ready_unix": ready,
                "ray_nodes": [{"id": n["NodeID"], "resources": n["Resources"]} for n in nodes]})
    if nccl:
        gpu_nodes = [node["NodeID"] for node in nodes if node["Resources"].get("GPU", 0)]
        if len(gpu_nodes) >= 2:
            placement = gpu_nodes[:2]
        elif gpu_nodes and nodes[node_ids.index(gpu_nodes[0])]["Resources"]["GPU"] >= 2:
            placement = gpu_nodes * 2
        else:
            raise ValueError("Optional NCCL validation requires two allocated GPUs")
        with tempfile.TemporaryDirectory(dir=output) as rendezvous:
            endpoint = (Path(rendezvous) / "nccl-store").as_uri()
            probe = ray.remote(num_cpus=0, num_gpus=1, max_retries=0)(nccl_rank)
            ranks = ray.get([probe.options(scheduling_strategy=affinity[node]).remote(rank, endpoint)
                             for rank, node in enumerate(placement)], timeout=90)
        if [row["node"] for row in ranks] != placement or len({row["gpu"] for row in ranks}) != 2:
            raise ValueError("NCCL ranks did not use their assigned distinct GPUs")
        atomic_json(output / "nccl_validation.json", {"bytes_per_rank": 1048576, "ranks": ranks})
    if len(nodes) < 2:
        if repeats:
            raise ValueError("Object transfer benchmarking requires two live Ray nodes")
        return

    store = min(n["Resources"].get("object_store_memory", 0) for n in nodes)
    sizes = TRANSFER_SIZES if repeats else TRANSFER_SIZES[:1]
    if store < 2 * max(sizes):
        raise ValueError(f"Request an object store of at least {2 * max(sizes) // MIB} MiB per node")
    consumers = ray.remote(num_cpus=1, max_retries=0)(verify_object)
    # Actor lifetime owns the ray.put objects. The driver receives only the
    # reference and expected digest, never the object bytes.
    @ray.remote(num_cpus=1)
    class Producer:
        def create(self, size, seed):
            return transfer_object(size, seed)

    rows = []
    for a, b in pairwise(node_ids):
        for sender, receiver in ((a, b), (b, a)):
            producer = Producer.options(scheduling_strategy=affinity[sender]).remote()
            consumer = consumers.options(scheduling_strategy=affinity[receiver])
            try:
                for size in sizes:
                    for repeat in range(-1, repeats or 1):  # one discarded warm-up per route and size
                        (ref,), expected = ray.get(producer.create.remote(size, int.from_bytes(os.urandom(8))), timeout=120)
                        started = time.perf_counter()
                        length, actual, destination = ray.get(consumer.remote(ref), timeout=120)
                        elapsed = time.perf_counter() - started
                        del ref
                        if (length, actual, destination) != (size, expected, receiver):
                            raise ValueError("Inter-node object transfer returned incorrect data or placement")
                        if repeat >= 0:
                            rows.append(dict(sender=sender, receiver=receiver, size_bytes=size, repetition=repeat,
                                             seconds=elapsed, mib_per_second=size / MIB / elapsed))
            finally:
                ray.kill(producer)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["size_bytes"]].append(row)
    summaries = {}
    for size, samples in grouped.items():
        metrics = {"samples": len(samples)}
        for key in ("seconds", "mib_per_second"):
            data = [sample[key] for sample in samples]
            metrics.update({f"mean_{key}": statistics.mean(data), f"median_{key}": statistics.median(data),
                            f"stdev_{key}": statistics.stdev(data) if len(data) > 1 else None})
        summaries[size] = metrics
    atomic_json(output / "ray_transfers.json", {"measurement": "Ray submission + transfer + SHA-256 + small result",
                "samples": rows, "statistics": summaries})
    with (output / "ray_transfers.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def monitor(output, metrics_port, interval=5):
    """Sample allocated CPUs and GPUs, job cgroup memory, and local Ray metrics."""
    import re
    from urllib.request import urlopen

    import psutil
    import torch

    resources, affinity = visible_resources(slurm=bool(os.getenv("SLURM_JOB_ID")))
    devices = {str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-")
               for i in range(resources["gpu"])}
    job = os.getenv("SLURM_JOB_ID", "")
    usage_file = None
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controller, relative = line.split(":", 2)
        match = re.search(rf"/job[_-]{re.escape(job)}(?=[/.]|$)", relative) if job else None
        if match and controller in {"", "memory"}:
            prefix = Path("/sys/fs/cgroup" if not controller else "/sys/fs/cgroup/memory")
            usage_file = prefix / relative[1:match.end()] / ("memory.current" if not controller else "memory.usage_in_bytes")
            break
    fields = ("unix", "affinity_cpu_percent", "job_memory_bytes", "host_available_bytes", "shm_used_bytes",
              "gpu_uuid", "gpu_util_percent", "gpu_memory_util_percent", "gpu_memory_used_mib",
              "ray_object_store_bytes", "ray_spilled_bytes_total", "ray_restored_bytes_total")
    psutil.cpu_percent(percpu=True)
    with output.open("w", newline="", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        while True:
            time.sleep(interval)
            loads = psutil.cpu_percent(percpu=True)
            vm, shm = psutil.virtual_memory(), os.statvfs("/dev/shm")
            row = dict(unix=time.time(), affinity_cpu_percent=statistics.mean(loads[i] for i in (affinity or range(len(loads)))),
                       job_memory_bytes=number(usage_file) if usage_file is not None else None,
                       host_available_bytes=vm.available, shm_used_bytes=(shm.f_blocks - shm.f_bfree) * shm.f_frsize)
            metric_names = {"ray_object_store_memory": "ray_object_store_bytes",
                            "ray_spilled_bytes_total": "ray_spilled_bytes_total",
                            "ray_restored_bytes_total": "ray_restored_bytes_total"}
            try:
                with urlopen(f"http://127.0.0.1:{metrics_port}/metrics", timeout=1) as response:
                    for line in response.read().decode().splitlines():
                        name = re.split(r"[{ ]", line, maxsplit=1)[0]
                        if name not in metric_names:
                            continue
                        if name == "ray_object_store_memory" and 'Location="MMAP_SHM"' not in line:
                            continue
                        field = metric_names[name]
                        row[field] = row.get(field, 0.) + float(line.rsplit(maxsplit=1)[-1])
            except (OSError, ValueError):
                pass
            gpu_written = False
            if devices:
                counters = command("nvidia-smi", "--query-gpu=uuid,utilization.gpu,utilization.memory,memory.used",
                                   "--format=csv,noheader,nounits")
                for uuid, gpu, mem, used in (map(str.strip, line.split(",")) for line in counters.splitlines()):
                    if uuid.removeprefix("GPU-") in devices:
                        writer.writerow({**row, "gpu_uuid": uuid, "gpu_util_percent": gpu,
                                         "gpu_memory_util_percent": mem, "gpu_memory_used_mib": used})
                        gpu_written = True
            if not gpu_written:
                writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="Probe for a direct trainer allocation")
    parser.add_argument("--node", type=Path, help="Write node hardware JSON, and emit launch resources as TSV")
    parser.add_argument("--local", type=Path, help="Write a local hardware report without Ray startup")
    parser.add_argument("--cluster", type=Path, help="Validate the existing cluster at RAY_ADDRESS")
    parser.add_argument("--monitor", type=Path, help="Sample Slurm allocation utilization every five seconds")
    parser.add_argument("--interval", type=float, default=5, help="Monitor sampling interval in seconds")
    parser.add_argument("--metrics-port", type=int)
    parser.add_argument("--transfers", type=int, default=0, help="Replications per transfer size and direction")
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--nccl", action="store_true", help="Verify a two-rank GPU all-reduce")
    parser.add_argument("--homogeneous-gpus", action="store_true")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if args.transfers < 0:
        parser.error("--transfers must be nonnegative")
    if args.monitor:
        monitor(args.monitor, args.metrics_port, interval=args.interval)
    elif args.node or args.local:
        report = hardware(slurm=bool(args.node), ray_limits=bool(args.node and not args.native))
        atomic_json(args.node or args.local, report)
        if args.node:
            memory, allocation = report["memory"], report["allocation"]
            print(allocation["cpu"], allocation["gpu"], memory["application_bytes"], memory["object_store_bytes"],
                  ",".join(map(str, report["cpu_affinity"])), report["slurm"]["STEP_GPUS"] or "-",
                  report["cuda_visible_devices"] or "-", sep="\t")
    elif args.cluster:
        import ray

        ray.init(address=os.environ["RAY_ADDRESS"], logging_level="ERROR")
        try:
            validate(ray, args.cluster, repeats=args.transfers, check_inputs=args.input,
                     homogeneous=args.homogeneous_gpus, nccl=args.nccl)
        finally:
            ray.shutdown()
    else:
        parser.error("select --node, --local, or --cluster")


if __name__ == "__main__":
    main()
