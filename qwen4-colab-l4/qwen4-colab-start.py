"""Download and serve Qwen4 on the connected Colab L4."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import fcntl
import os
import subprocess

from huggingface_hub import hf_hub_download


ROOT = Path('/content/qwen4-l4')
TAG = 'b13065'
REPO = 'SC117/Qwen4-35B-A3B-abliterated-UD-GGUF'
REVISION = 'adc42b50ad912f36717a5c8836bd1922a18caac7'
QUANT = 'UD-Q3_K_XL'
MODEL = 'qwen4-35b-a3b-abliterated'
ARCHIVE_SUFFIX = f'llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz'
BIN_DIR = ROOT / 'llama' / f'llama-{TAG}'
SERVER = BIN_DIR / 'llama-server'


def download_model(part):
    name = f'{QUANT}/Qwen4-35B-A3B-abliterated-{QUANT}-{part:05d}-of-00002.gguf'
    return hf_hub_download(REPO, name, revision=REVISION, local_dir=ROOT / 'model')


def download_server():
    target = BIN_DIR.parent
    target.mkdir(exist_ok=True)
    for name in (ARCHIVE_SUFFIX, f'cudart-{ARCHIVE_SUFFIX}'):
        archive = ROOT / name
        if not archive.exists():
            partial = archive.with_name(name + '.tmp')
            url = f'https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{name}'
            subprocess.run(['curl', '-fLsS', '--retry', '3', '-o', str(partial), url], check=True)
            partial.replace(archive)
        subprocess.run(['tar', '-xzf', str(archive), '-C', str(target)], check=True)
    if not SERVER.is_file():
        raise RuntimeError('llama.cpp release did not contain llama-server')


def prepare_stock():
    if not SERVER.is_file():
        download_server()
    cudart = BIN_DIR.parent / f'cudart-{ARCHIVE_SUFFIX.removesuffix(".tar.gz")}'
    libraries = [str(BIN_DIR), str(cudart), '/usr/lib64-nvidia']
    if os.environ.get('LD_LIBRARY_PATH'):
        libraries.append(os.environ['LD_LIBRARY_PATH'])
    return SERVER, {**os.environ, 'LD_LIBRARY_PATH': ':'.join(libraries)}


def main(context, value_cache, key_cache='q8_0', draft_depth=0, backend_sampling=False, sparse_q4=False):
    ROOT.mkdir(exist_ok=True)
    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True,
    ).splitlines()
    if gpu != ['NVIDIA L4']:
        raise RuntimeError(f'Expected a single Colab L4. Found {gpu}.')

    prepare_server = prepare_stock
    if sparse_q4:
        from qwen4_sparse_cuda import prepare
        prepare_server = partial(prepare, ROOT)
    with (ROOT / 'download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(f'Preparing {REPO} {QUANT} and the CUDA engine.', flush=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            server = pool.submit(prepare_server)
            first = pool.submit(download_model, 1)
            second = pool.submit(download_model, 2)
            model = first.result()
            second.result()
            server_path, env = server.result()

    args = [
        str(server_path), '--model', model, '--alias', MODEL,
        '--host', '127.0.0.1', '--port', '8091', '--parallel', '1',
        '--ctx-size', str(context), '--n-gpu-layers', '99', '--fit', 'off',
        '--override-tensor', 'per_layer_token_embd=CPU',
        '--flash-attn', 'on', '--cache-type-k', key_cache, '--cache-type-v', value_cache,
        '--batch-size', '512', '--ubatch-size', '128', '--jinja',
    ]
    if draft_depth:
        args.extend(['--spec-type', 'draft-mtp', '--spec-draft-n-max', str(draft_depth)])
    if backend_sampling:
        args.append('--backend-sampling')
    sampler = 'GPU' if backend_sampling else 'CPU'
    print(
        f'Starting {MODEL} with {context:,} context, {key_cache}/{value_cache} cache, '
        f'MTP draft depth {draft_depth}, and {sampler} sampling.', flush=True,
    )
    os.execve(server_path, args, env)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('context', type=int)
    parser.add_argument('value_cache')
    parser.add_argument('key_cache', nargs='?', default='q8_0')
    parser.add_argument('draft_depth', nargs='?', type=int, default=0)
    parser.add_argument('--backend-sampling', action='store_true')
    parser.add_argument('--sparse-q4', action='store_true')
    main(**vars(parser.parse_args()))
