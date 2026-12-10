"""Attach Qwen4 to a browser-connected Colab L4 and expose it to OMP."""

import argparse
from base64 import b64encode
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from colab_cli.common import State
from colab_cli.runtime import ColabRuntime
from colab_cli.state import SessionState

from colab_kernel_http import serve_kernel_http


HOME = Path.home()
ROOT = Path(__file__).resolve().parent
STATE = HOME / '.config' / 'colab-glm53'
CONFIG = STATE / 'sessions.json'
STOP = STATE / 'stop-qwen4'
SESSION = 'qwen4'
LOCAL_PORT = 18101
REMOTE_PORT = 8091
SSH_KEY = Path(os.environ.get('QWEN4_COLAB_SSH_KEY') or HOME / '.ssh' / 'id_ed25519_colab_glm53').expanduser()
BEST_PROFILE = ROOT / 'l4-tuning' / 'best-config.json'
BASELINE = {
    'context': 262144, 'key_cache': 'q8_0', 'value_cache': 'q8_0',
    'draft_depth': 0, 'backend_sampling': False, 'sparse_q4': False,
}


def register_runtime():
    state = State()
    state.config_path = str(CONFIG)
    registered, active = state.sync_sessions()
    if SESSION in registered:
        if registered[SESSION].accelerator != 'L4':
            raise SystemExit('The registered Qwen session is not an L4.')
        return

    candidates = [item for item in active if item.accelerator.value == 'L4']
    if len(candidates) != 1:
        raise SystemExit(f'Connect one L4 in Colab first. Found {len(candidates)}.')
    runtime = candidates[0]
    if any(session.endpoint == runtime.endpoint for session in registered.values()):
        raise SystemExit('The L4 is already registered to another launcher.')
    proxy = runtime.runtime_proxy_info
    state.store.add(SessionState(
        name=SESSION, endpoint=runtime.endpoint, url=proxy.url, token=proxy.token,
        token_expires_at=proxy.expires_at(), variant=runtime.variant.name,
        accelerator=runtime.accelerator.value, machine_shape=runtime.machine_shape.name,
    ))


def colab(*args, **kwargs):
    entrypoint = Path(sys.executable).with_name('colab.exe')
    if not entrypoint.is_file():
        installed = shutil.which('colab')
        entrypoint = Path(installed) if installed else HOME / '.local' / 'bin' / 'colab.exe'
    return subprocess.run([str(entrypoint), '--config', str(CONFIG), *args], check=True, **kwargs)


def start(context, key_cache, value_cache, draft_depth, backend_sampling, sparse_q4):
    register_runtime()
    files = {'start.py': ROOT / 'qwen4-colab-start.py'}
    settings = [str(context), value_cache, key_cache, str(draft_depth)]
    if backend_sampling:
        settings.append('--backend-sampling')
    if sparse_q4:
        settings.append('--sparse-q4')
        files.update({
            'qwen4_sparse_cuda.py': ROOT / 'qwen4_sparse_cuda.py',
            'q4-sparse-b13077.patch': ROOT / 'l4-tuning' / 'q4-sparse-b13077.patch',
        })
    encoded = {name: b64encode(path.read_bytes()).decode('ascii') for name, path in files.items()}
    bootstrap = f'''
import base64, os, subprocess
from pathlib import Path

base = Path('/content/qwen4-l4')
base.mkdir(exist_ok=True)
path = base / 'start.py'
for name, data in {encoded!r}.items():
    (base / name).write_bytes(base64.b64decode(data))
with (base / 'server.log').open('ab') as log:
    args = ['flock', '-n', str(base / 'server.lock'), 'python3', '-u', str(path), *{settings!r}]
    subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                     env={{**os.environ, 'HF_XET_HIGH_PERFORMANCE': '1'}}, start_new_session=True)
print('Qwen startup requested. Progress: /content/qwen4-l4/server.log')
'''
    state = State()
    state.config_path = str(CONFIG)
    session = state.get_session(SESSION)

    def save_kernel(kernel_id):
        session.kernel_id = kernel_id
        state.store.add(session)

    runtime = ColabRuntime(
        session.url, session.token, kernel_id=session.kernel_id, on_kernel_started=save_kernel,
    )
    try:
        for output in runtime.execute_code(bootstrap, timeout=25):
            if output.get('output_type') == 'error':
                raise RuntimeError(output.get('evalue', 'Colab startup failed'))
            if output.get('output_type') == 'stream':
                print(output.get('text', ''), end='')
    finally:
        runtime.stop()
    start_relay()


def start_relay():
    STOP.unlink(missing_ok=True)
    uv = shutil.which('uv')
    if not uv:
        raise SystemExit('uv is required to start the Qwen4 relay.')
    with (ROOT / 'qwen4-relay.log').open('ab') as log:
        subprocess.Popen(
            [uv, 'run', '--no-project', '--python', '3.13', '--with', 'google-colab-cli==0.8.1',
             'python', '-B', '-u', __file__, 'Relay'], cwd=ROOT, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
    print(f'OMP endpoint: http://127.0.0.1:{LOCAL_PORT}/v1')


def try_ssh_relay():
    ssh = shutil.which('ssh')
    uvx = shutil.which('uvx')
    if not (ssh and uvx and SSH_KEY.is_file()):
        return
    state = State()
    state.config_path = str(CONFIG)
    session = state.get_session(SESSION, ignore_missing_session=True)
    if not session:
        return
    proxy = subprocess.list2cmdline([
        uvx, '--from', 'google-colab-cli==0.8.1', 'colab', '--config', str(CONFIG),
        'ssh', '--proxy-mode', '-s', SESSION, '-i', str(SSH_KEY), '--colab-internal-mode', 'cmd',
    ])
    argv = [
        ssh, '-N', '-L', f'127.0.0.1:{LOCAL_PORT}:127.0.0.1:{REMOTE_PORT}', '-i', str(SSH_KEY),
        '-o', f'ProxyCommand={proxy}', '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes',
        '-o', 'StrictHostKeyChecking=accept-new', '-o', f'HostKeyAlias={session.endpoint}',
        '-o', f'UserKnownHostsFile={(STATE / "qwen4-known-hosts").as_posix()}', '-o', 'ConnectTimeout=30',
        '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3',
        'root@colab-runtime',
    ]
    print('Opening the local Qwen4 SSH tunnel.', flush=True)
    try:
        with subprocess.Popen(argv, stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW) as tunnel:
            while tunnel.poll() is None and not STOP.exists():
                time.sleep(0.5)
            if tunnel.poll() is None:
                tunnel.terminate()
    except OSError as error:
        print(f'Qwen4 SSH tunnel failed: {type(error).__name__}', flush=True)


def run_relay():
    with (STATE / 'qwen4-relay.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return
        try_ssh_relay()
        if STOP.exists():
            return
        serve_kernel_http(
            CONFIG, SESSION, STOP, local_port=LOCAL_PORT, remote_port=REMOTE_PORT,
            request_timeout=1800, reuse_kernel_session=False, local_clients_only=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('Attach', 'Status', 'Stop', 'Reconnect', 'Relay'))
    parser.add_argument('--baseline', action='store_true', help='Use the original Q8 cache and disable drafting.')
    parser.add_argument('--context', type=int)
    parser.add_argument('--key-cache', choices=('q8_0', 'q4_0'))
    parser.add_argument('--value-cache', choices=('q8_0', 'q4_0'))
    parser.add_argument('--draft-depth', type=int, help='MTP draft depth. Zero disables drafting.')
    parser.add_argument('--backend-sampling', action=argparse.BooleanOptionalAction)
    parser.add_argument('--sparse-q4', action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)

    if args.action == 'Attach':
        settings = BASELINE.copy()
        if BEST_PROFILE.is_file() and not args.baseline:
            with BEST_PROFILE.open(encoding='utf-8') as profile:
                settings.update(json.load(profile)['launch'])
        for name in settings:
            value = getattr(args, name)
            if value is not None:
                settings[name] = value
        if settings['context'] <= 0 or settings['draft_depth'] < 0:
            parser.error('Context must be positive and draft depth must be nonnegative.')
        if settings['sparse_q4'] and (settings['key_cache'], settings['value_cache']) != ('q4_0', 'q4_0'):
            parser.error('The sparse Q4 profile requires four-bit keys and values.')
        start(**settings)
    elif args.action == 'Status':
        colab('status', '-s', SESSION)
    elif args.action == 'Stop':
        STOP.touch()
        colab('stop', '-s', SESSION)
    elif args.action == 'Reconnect':
        start_relay()
    else:
        run_relay()


if __name__ == '__main__':
    main()
