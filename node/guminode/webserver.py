"""The web server behind the API and the dashboard."""
import socketserver
from http.server import ThreadingHTTPServer


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self):
        """Python's own version looks up this machine's full name first.  Without a working name server, for
        example offline, that can take half a minute, and nothing here uses the name."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
