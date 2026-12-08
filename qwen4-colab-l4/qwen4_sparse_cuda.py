"""Build the pinned Q4 sparse attention backend for a Colab L4."""

from hashlib import file_digest
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


TAG = 'b13077'
COMMIT = '9b2d8001a3c9a1451e5de7cc480833801b8f4b82'
ARCHIVE = f'llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz'
CHECKSUMS = {
    ARCHIVE: 'e9433b0e57bccae9555d17a923643f4a0cb71d16ceaccc9c6c7b3aa44b56995a',
    f'cudart-{ARCHIVE}': '8a0b14a23e983a3407f355e94e05386ae74c903fb5603d98fc72a5491d86e6db',
}
RELEASE = f'https://github.com/ggml-org/llama.cpp/releases/download/{TAG}'
CUDA = Path('/usr/local/cuda')


def download(url, destination, expected_hash=None):
    subprocess.run(
        ['curl', '-fLsS', '--retry', '3', '-o', destination, url], check=True,
    )
    if expected_hash:
        with destination.open('rb') as archive:
            actual_hash = file_digest(archive, 'sha256').hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(f'Checksum mismatch for {destination.name}.')


def prepare(root):
    engine = root / 'derivatives' / f'{TAG}-sm89'
    release_dir = root / 'llama' / TAG
    cudart = release_dir / f'cudart-{ARCHIVE.removesuffix(".tar.gz")}'
    libraries = [str(engine), str(CUDA / 'lib64'), str(cudart), '/usr/lib64-nvidia']
    if os.environ.get('LD_LIBRARY_PATH'):
        libraries.append(os.environ['LD_LIBRARY_PATH'])
    env = {
        **os.environ,
        'LD_LIBRARY_PATH': ':'.join(libraries),
        'GGML_CUDA_FA_Q4_0_SPARSE': '1',
    }
    server = engine / 'llama-server'
    if all(path.is_file() for path in (server, engine / 'libggml-cuda.so')):
        return server, env

    print(f'Building llama.cpp {TAG} CUDA sparse attention for the NVIDIA L4.', flush=True)
    release_dir.mkdir(parents=True, exist_ok=True)
    engine.mkdir(parents=True, exist_ok=True)
    patch = Path(__file__).with_name('q4-sparse-b13077.patch')
    with TemporaryDirectory(dir=root) as temporary:
        work = Path(temporary)
        for name, digest in CHECKSUMS.items():
            download(f'{RELEASE}/{name}', work / name, digest)
            subprocess.run(['tar', '-xzf', work / name, '-C', release_dir], check=True)
        source_archive = work / 'source.tar.gz'
        download(f'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{COMMIT}', source_archive)
        subprocess.run(['tar', '-xzf', source_archive, '-C', work], check=True)
        source = work / f'llama.cpp-{COMMIT}'
        subprocess.run(
            ['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', patch],
            cwd=source, check=True,
        )
        build = work / 'build'
        subprocess.run([
            'cmake', '-S', source, '-B', build, '-DGGML_CUDA=ON',
            f'-DCMAKE_CUDA_COMPILER={CUDA / "bin" / "nvcc"}',
            '-DCMAKE_CUDA_ARCHITECTURES=89', '-DCMAKE_BUILD_TYPE=Release',
            '-DGGML_BACKEND_DL=ON', '-DGGML_NATIVE=OFF', '-DLLAMA_BUILD_TESTS=OFF',
            '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_TOOLS=OFF',
        ], check=True)
        subprocess.run(
            ['cmake', '--build', build, '--target', 'ggml-cuda', '--parallel', str(min(os.cpu_count() or 1, 8))],
            check=True,
        )
        stock = release_dir / f'llama-{TAG}'
        for library in stock.glob('lib*.so*'):
            if library.name == 'libggml-cuda.so':
                continue
            link = engine / library.name
            link.unlink(missing_ok=True)
            link.symlink_to(library)
        shutil.copy2(build / 'bin' / 'libggml-cuda.so', engine / 'libggml-cuda.so')
        staged_server = engine / 'llama-server.tmp'
        shutil.copy2(stock / 'llama-server', staged_server)
        devices = subprocess.check_output(
            [staged_server, '--list-devices'], env=env, text=True, stderr=subprocess.STDOUT,
        )
        if 'CUDA0: NVIDIA L4' not in devices:
            raise RuntimeError(f'The compiled CUDA backend did not detect the NVIDIA L4.\n{devices}')
        staged_server.replace(server)
    return server, env
