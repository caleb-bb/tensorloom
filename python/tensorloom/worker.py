"""Long-lived Python end of Elixir's compiler bridge (TL-23).

Each ``Tensorloom.PythonWorker.Instance`` in Elixir's worker pool starts
``python -m tensorloom.worker`` once and sends it one JSON request per line,
``{"action", "request"}``, with the actions and requests of
``python -m tensorloom.cli``. Each request
gets one JSON line back: ``{"output": text}`` with what the one-shot command
prints on success, or ``{"error": text}`` with what it prints on failure.

While a request runs, graph actions that need Elixir go back up the same pipes
as ``{"call": request}`` lines and are answered by ``{"reply": response}``
lines, so no second Elixir process starts.
"""

import json
import os
import sys
import traceback


class Channel:
    """Line-delimited JSON to and from the Elixir VM that started this process."""

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        # Set when a call is interrupted before its reply is read. The reply
        # would be taken as the answer to a later call, so the worker exits.
        self.broken = False

    def send(self, message):
        self.writer.write(json.dumps(message) + "\n")
        self.writer.flush()

    def call(self, request_line):
        try:
            self.writer.write('{"call": ' + request_line + "}\n")
            self.writer.flush()
            line = self.reader.readline()
        except BaseException:
            self.broken = True
            raise
        if not line:
            raise EOFError("Elixir closed the worker channel")
        return json.loads(line)["reply"]


def main():
    # The protocol gets a private copy of standard output. Anything else
    # written there, including by native code, goes to standard error.
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    channel = Channel(sys.stdin, protocol)
    try:
        from . import cli, compiler

        compiler.use_channel(channel)
    except Exception:
        startup = traceback.format_exc()
        cli = None

    while line := sys.stdin.readline():
        message = json.loads(line)
        if cli is None:
            channel.send({"error": startup})
            continue
        try:
            response = {"output": cli.run(message["action"], message["request"])}
        except cli.REPORTED as exc:
            response = {"error": cli.report(exc) + "\n"}
        except Exception as exc:
            response = {"error": "".join(traceback.format_exception(exc))}
        if channel.broken:
            # Exit without answering: Elixir reports the exit for this request
            # and starts a fresh worker for the next one.
            return
        channel.send(response)


if __name__ == "__main__":
    main()
