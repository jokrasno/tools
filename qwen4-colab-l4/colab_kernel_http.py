"""Relay the local Maya API through the authenticated Colab notebook."""

import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from colab_cli.common import State
from colab_cli.runtime import ColabRuntime


REMOTE_REQUEST = '''
import base64, http.client, json

def maya_relay(method, path, headers, body, port, timeout):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        connection.request(method, path, body=base64.b64decode(body) if body else None, headers=headers)
        response = connection.getresponse()
        content_type = response.getheader('Content-Type', 'application/octet-stream')
        print('MAYA_STATUS ' + json.dumps([response.status, content_type]), flush=True)
        read = response.readline if content_type.startswith('text/event-stream') else response.read1
        while chunk := read(16384):
            print('MAYA_DATA ' + base64.b64encode(chunk).decode('ascii'), flush=True)
    except OSError as error:
        print('MAYA_ERROR ' + str(error), flush=True)
    finally:
        connection.close()
'''


def serve_kernel_http(
    config_path, session_name, stop_file, *, local_port=18100, remote_port=8090,
    request_timeout=300, reuse_kernel_session=True, local_clients_only=False,
):
    kernel_lock = Lock()
    state = State()
    state.config_path = str(config_path)
    local_hosts = {f'127.0.0.1:{local_port}', f'localhost:{local_port}'}
    local_origins = {f'http://{host}' for host in local_hosts}

    class Handler(BaseHTTPRequestHandler):
        def relay(self):
            if local_clients_only:
                host = self.headers.get('Host', '').lower()
                origin = self.headers.get('Origin')
                if (host not in local_hosts or (origin is not None and origin not in local_origins)
                        or self.headers.get('Sec-Fetch-Site') == 'cross-site'):
                    self.send_error(403, 'The Colab relay accepts requests from local clients only')
                    return
            address = urlsplit(self.path)
            if address.scheme or address.netloc or not address.path.startswith('/'):
                self.send_error(400, 'Expected a local Maya API path')
                return

            headers = {
                name: self.headers[name]
                for name in ('Content-Type', 'Accept', 'anthropic-version', 'anthropic-beta')
                if name in self.headers
            }
            body = self.rfile.read(int(self.headers.get('Content-Length', '0')))
            arguments = (
                self.command, self.path, headers, base64.b64encode(body).decode('ascii'),
                remote_port, request_timeout,
            )
            code = f'{REMOTE_REQUEST}\nmaya_relay{arguments!r}\n'
            started = False
            pending = ''

            def forward_output(output):
                nonlocal pending, started
                if output.get('output_type') != 'stream' or output.get('name') != 'stdout':
                    return
                pending += output.get('text', '')
                while '\n' in pending:
                    line, pending = pending.split('\n', 1)
                    kind, _, value = line.partition(' ')
                    if kind == 'MAYA_STATUS' and not started:
                        status, content_type = json.loads(value)
                        self.send_response(status)
                        self.send_header('Content-Type', content_type)
                        self.end_headers()
                        started = True
                    elif kind == 'MAYA_DATA' and started:
                        self.wfile.write(base64.b64decode(value))
                        self.wfile.flush()
                    elif kind == 'MAYA_ERROR':
                        print(f'Maya relay: {value}', flush=True)

            try:
                with kernel_lock:
                    session = state.get_session(session_name, ignore_missing_session=True)
                    if session:
                        runtime = ColabRuntime(
                            session.url, session.token,
                            kernel_id=session.kernel_id,
                            session_id=session.session_id if reuse_kernel_session else None,
                        )
                        try:
                            runtime.execute_code(
                                code, output_hook=forward_output, timeout=request_timeout + 15,
                            )
                        finally:
                            runtime.stop()
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as error:
                print(f'Colab relay failed: {type(error).__name__}', flush=True)
            if not started:
                self.send_error(502, 'Maya did not respond in Colab')

        do_GET = relay
        do_HEAD = relay
        do_POST = relay

    with ThreadingHTTPServer(('127.0.0.1', local_port), Handler) as server:
        server.timeout = 1
        print(f'Colab notebook relay listening at http://127.0.0.1:{local_port}/', flush=True)
        while not Path(stop_file).exists():
            server.handle_request()
