"""GPU selection without allocating CUDA contexts."""
import argparse
import csv
import io
import os
import subprocess


def select(ids, minimum_free_gib=25):
    selected = ids.split(',')
    if not selected or any(not x.isdigit() for x in selected) or len(set(selected)) != len(selected):
        raise ValueError('GPU IDs must be unique comma-separated physical indices')
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.used',
                                   '--format=csv,noheader,nounits'], text=True)
    devices = {r[0].strip(): [x.strip() for x in r] for r in csv.reader(io.StringIO(raw))}
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'], text=True)
    busy = {r[0].strip() for r in csv.reader(io.StringIO(apps)) if r}
    result = []
    for index in selected:
        if index not in devices:
            raise ValueError(f'Unknown physical GPU {index}')
        _, uuid, total, used = devices[index]
        if uuid in busy or float(used) > 512:
            raise RuntimeError(f'GPU {index} is occupied ({used} MiB); no process was started')
        if (float(total)-float(used))/1024 < minimum_free_gib:
            raise RuntimeError(f'GPU {index} has insufficient free memory')
        result.append(uuid)
    return ','.join(result)


def initialize_warp(expected):
    import warp as wp
    import warp.torch
    if wp.__version__ != '1.8.1':
        raise RuntimeError(f'Expected warp-lang 1.8.1, imported {wp.__version__}')
    wp.init()
    devices = wp.get_cuda_devices()
    uuids = [str(getattr(d, 'uuid', '')) for d in devices]
    if len(devices) != expected or len(set(uuids)) != expected or any(not u.startswith('GPU-') for u in uuids):
        raise RuntimeError('Warp CUDA device mapping is invalid')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if all(v.startswith('GPU-') for v in visible) and uuids != visible:
        raise RuntimeError('Warp CUDA ordering differs from selected devices')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--minimum-free-gib', type=float, default=25)
    a = parser.parse_args()
    print(select(a.ids, a.minimum_free_gib))
