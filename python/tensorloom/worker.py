"""Long-lived Python end of Elixir's compiler bridge (TL-23).

Each ``Tensorloom.PythonWorker.Instance`` in Elixir's worker pool starts
``python -m tensorloom.worker LOG`` once and sends it one JSON request per
line, ``{"action", "request"}``, with the actions and requests of
``python -m tensorloom.cli``. Each request gets one JSON line back:
``{"output": text}`` with what the one-shot command prints on success, or
``{"error": text}`` with what it prints on failure.

Elixir starts this process with standard error appended to the file ``LOG``
and its own standard error on descriptor 3. Whatever the process prints while
it handles a request is collected from ``LOG``. A failure message starts with
it, as the one-shot command's combined output did. After a success it is
passed on to Elixir's standard error. If the process dies, Elixir reads
``LOG`` itself.

While a request runs, graph actions that need Elixir go back up the same pipes
as ``{"call": request}`` lines and are answered by ``{"reply": response}``
lines, so no second Elixir process starts. All lines are UTF-8.
"""

import json
import os
import sys
import traceback

CONSOLE = 3  # Elixir's standard error, set up by Tensorloom.PythonWorker.Instance


class Channel:
    """Line-delimited JSON to and from the Elixir VM that started this process."""

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        # Set when a call is interrupted before its reply is read. The reply
        # would be taken as the answer to a later call, so the worker exits.
        self.broken = False
        # Set when Elixir has closed the pipes. Nobody will read LOG then.
        self.gone = False

    def send(self, message):
        self.writer.write(json.dumps(message) + "\n")
        self.writer.flush()

    def call(self, request_line):
        try:
            self.writer.write('{"call": ' + request_line + "}\n")
            self.writer.flush()
            line = self.reader.readline()
        except BrokenPipeError:
            self.broken = self.gone = True
            raise
        except BaseException:
            self.broken = True
            raise
        if not line:
            self.broken = self.gone = True
            raise EOFError("Elixir closed the worker channel")
        return json.loads(line)["reply"]


class Log:
    """What this process prints, collected one request at a time."""

    def __init__(self, path):
        self.path = path
        self.reader = os.open(path, os.O_RDONLY)

    def take(self):
        """Return and clear everything printed since the last call."""
        sys.stderr.flush()
        data = os.pread(self.reader, os.fstat(self.reader).st_size, 0)
        os.ftruncate(2, 0)  # descriptor 2 appends, so later writes start at 0
        return data

    def remove(self):
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


def forward(data):
    """Pass output from a successful request on to Elixir's standard error."""
    try:
        while data:
            data = data[os.write(CONSOLE, data) :]
    except OSError:
        pass


def main():
    log = Log(sys.argv[1])
    # The protocol gets a private copy of standard output. Anything else
    # written there, including by native code, goes to the log.
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stdin.reconfigure(encoding="utf-8")
    channel = Channel(sys.stdin, protocol)
    try:
        from . import cli, compiler

        compiler.use_channel(channel)
    except Exception:
        startup = traceback.format_exc()
        cli = None

    while line := sys.stdin.readline():
        message = json.loads(line)
        output = error = None
        if cli is None:
            error = startup
        else:
            try:
                output = cli.run(message["action"], message["request"])
            except cli.REPORTED as exc:
                error = cli.report(exc) + "\n"
            except Exception as exc:
                error = "".join(traceback.format_exception(exc))
        if channel.broken:
            # Exit without answering. If Elixir is still there, it reports
            # the exit, with LOG, and starts a fresh worker.
            if channel.gone:
                log.remove()
            return
        printed = log.take()
        if error is None:
            forward(printed)
            response = {"output": output}
        else:
            response = {"error": printed.decode("utf-8", "replace") + error}
        try:
            channel.send(response)
        except BrokenPipeError:
            break  # Elixir has gone
    log.remove()


if __name__ == "__main__":
    main()
