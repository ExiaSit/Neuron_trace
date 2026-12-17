"""Application-level timings. Nested spans are exclusive within each worker thread."""
from collections import Counter
from contextlib import contextmanager
from functools import wraps
import json
import os
from pathlib import Path
import sys
import threading
import time


class IOClock:
    def __init__(self, stage):
        self.stage = stage
        self.start = time.time()
        self.begin = time.monotonic()
        self.lock = threading.Lock()
        self.thread = threading.local()
        self.next_report = self.begin + 30
        self.seconds = Counter()
        self.bytes = Counter()

    @contextmanager
    def span(self, key):
        parent = getattr(self.thread, 'active', None)
        current = [time.monotonic(), 0.]
        self.thread.active = current
        try:
            yield
        finally:
            elapsed = time.monotonic() - current[0]
            self.thread.active = parent
            if parent is not None:
                parent[1] += elapsed
            with self.lock:
                self.seconds[key] += elapsed - current[1]
                progress = time.monotonic() >= self.next_report
                if progress:
                    self.next_report = time.monotonic() + 30
            if progress:
                self.report('progress')

    def timed(self, key):
        def decorate(func):
            @wraps(func)
            def measured(*args, **kwargs):
                with self.span(key):
                    return func(*args, **kwargs)
            return measured
        return decorate

    @staticmethod
    def read_key(source):
        return 'image_read'

    def open_fd(self, source):
        with self.span(self.read_key(source)):
            return os.open(source, os.O_RDONLY)

    def pread(self, source, fd, size, offset):
        key = self.read_key(source)
        with self.span(key):
            data = os.pread(fd, size, offset)
        with self.lock:
            self.bytes[key] += len(data)
        return data

    def report(self, status):
        with self.lock:
            record = dict(stage=self.stage, start=self.start, status=status,
                          wall_s=round(time.monotonic()-self.begin, 6),
                          worker_s={k:round(v, 8) for k,v in self.seconds.items()},
                          pread_bytes=dict(self.bytes))
            if hasattr(self,'item'):
                record['item'] = self.item
            # Emit a single line even when several neighbor processes finish together.
            sys.stdout.write('IO_TIME ' + json.dumps(record) + '\n')
            sys.stdout.flush()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.report('failed' if exc_type else 'complete')
