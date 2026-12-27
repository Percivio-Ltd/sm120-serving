"""Read local windows or exact Hub byte ranges and validate shard inventories."""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import re
import struct
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

import numpy as np

from .formats import ALIASES, STORAGE

HUB = 'https://huggingface.co'
INDEX = 'model.safetensors.index.json'
MAX_HEADER = 32 << 20
MAX_JSON = 64 << 20


def _unique(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError('duplicate JSON key')
    return result


def _invalid(_value):
    raise ValueError('non-finite JSON number')


def _number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('non-finite JSON number')
    return result


def parse(raw):
    return json.loads(raw.decode('utf-8'), object_pairs_hook=_unique, parse_constant=_invalid, parse_float=_number)


def _token():
    value = os.environ.get('HF_TOKEN', '').strip()
    if not value:
        try:
            value = (Path.home() / '.cache' / 'huggingface' / 'token').read_text().strip()
        except FileNotFoundError:
            return None
    if value and not value.isprintable():
        raise ValueError('invalid Hub credential')
    return value


def _shard_name(name):
    if (not isinstance(name, str) or not name.endswith('.safetensors') or '\\' in name
            or any(part in ('', '.', '..') for part in name.split('/'))):
        raise ValueError('invalid shard name')
    return name


class Source:
    def __init__(self, location, base_url=HUB):
        self.location = str(location)
        self.sizes = {}
        self.versions = {}
        self.remote = self.location.startswith('hf://')
        if not self.remote:
            self.root = Path(location)
            if not self.root.is_dir():
                raise ValueError('expected a checkpoint directory')
            return

        match = re.fullmatch(r'hf://([\w.-]+/[\w.-]+)(?:@([\w./-]+))?', self.location)
        if not match:
            raise ValueError('expected hf://org/repo[@revision]')
        self.repo, rev = match.groups()
        self.rev = rev or 'main'
        if any(p in ('', '.', '..') for p in (self.repo + '/' + self.rev).split('/')):
            raise ValueError('invalid Hub repository or revision')
        self.commit = self.rev if re.fullmatch('[0-9a-f]{40}', self.rev) else None
        self.base = base_url.rstrip('/')
        parsed = urlsplit(self.base)
        if (parsed.scheme not in ('http', 'https') or not parsed.hostname
                or parsed.username is not None or parsed.query or parsed.fragment):
            raise ValueError('expected an HTTP(S) Hub base URL')
        self.auth = _token() if self.base == HUB else None

    def provenance(self):
        if self.remote:
            return dict(repo=self.repo, revision=self.rev, commit=self.commit, hub=self.base == HUB)
        return dict(source='local')

    def _get(self, name, start=None, size=None):
        rev = quote(self.commit or self.rev, safe='')
        url = f'{self.base}/{self.repo}/resolve/{rev}/{quote(name)}'
        request = Request(url, headers={'Accept-Encoding': 'identity'})
        if self.auth:
            # Never forward credentials to a redirected storage endpoint.
            request.add_unredirected_header('Authorization', 'Bearer ' + self.auth)
        if start is not None:
            request.add_header('Range', f'bytes={start}-{start + size - 1}')
        try:
            with urlopen(request, timeout=60) as response:
                headers = response.headers
                commit = headers.get('X-Repo-Commit')
                if commit:
                    if not re.fullmatch('[0-9a-fA-F]{40}', commit) or self.commit not in (None, commit):
                        raise ValueError('invalid or changing Hub commit')
                    self.commit = commit
                if headers.get('Content-Encoding', 'identity') != 'identity':
                    raise ValueError('expected uncompressed Hub response')
                if start is None:
                    if response.status != 200:
                        raise ValueError('expected complete JSON response')
                    return _read_json(response)
                # Check status and the exact interval *before* reading the body.
                interval = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', headers.get('Content-Range', ''))
                if response.status != 206 or not interval:
                    raise ValueError('Hub did not honor HTTP Range')
                first, last, total = map(int, interval.groups())
                if (first != start or last != start + size - 1 or last >= total
                        or self.sizes.setdefault(name, total) != total
                        or int(headers.get('Content-Length', size)) != size):
                    raise ValueError('inconsistent Hub byte range')
                etag = headers.get('ETag')
                if etag and self.versions.setdefault(name, etag) != etag:
                    raise ValueError('Hub shard changed during comparison')
                data = response.read(size)
                if len(data) != size:
                    raise ValueError('short Hub byte range')
                return data
        except HTTPError as exc:
            exc.close()
            if start is None and exc.code == 404:
                return None
            raise ValueError(f'Hub HTTP {exc.code} reading {name}') from None
        except (URLError, OSError, UnicodeError, HTTPException):
            raise ValueError(f'Hub transfer failed reading {name}') from None

    def metadata(self, name):
        if self.remote:
            return self._get(name)
        try:
            with (self.root / name).open('rb') as src:
                return _read_json(src)
        except FileNotFoundError:
            return None

    def window(self, name, start, size):
        if not size:
            return b''
        if self.remote:
            return self._get(name, start, size)
        with (self.root / name).open('rb') as src:
            stat = os.fstat(src.fileno())
            version = (stat.st_dev, stat.st_ino, stat.st_mtime_ns)
            if self.versions.setdefault(name, version) != version:
                raise ValueError(f'shard changed during comparison: {name}')
            total = stat.st_size
            if self.sizes.setdefault(name, total) != total or start + size > total:
                raise ValueError(f'truncated or changing shard {name}')
            # Unmap each window. A long-lived mapping can retain a whole shard in RSS.
            pad = start % mmap.ALLOCATIONGRANULARITY
            with mmap.mmap(src.fileno(), size + pad, access=mmap.ACCESS_READ, offset=start - pad) as mm:
                return mm[pad:]

    def inventory(self, allow_empty=False):
        raw = self.metadata(INDEX)
        self.index_sha256 = digest(raw)
        mapping = None
        if raw is not None:
            index = parse(raw)
            mapping = index.get('weight_map') if isinstance(index, dict) else None
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError('invalid weight_map in shard index')
            shards = sorted({_shard_name(v) for v in mapping.values()})
        elif self.remote:
            shards = ['model.safetensors']
        else:
            shards = sorted(p.name for p in self.root.glob('*.safetensors'))
        result = {}
        self.headers = {}
        for shard in shards:
            length = struct.unpack('<Q', self.window(shard, 0, 8))[0]
            if not 2 <= length <= MAX_HEADER or length + 8 > self.sizes[shard]:
                raise ValueError(f'invalid header length in {shard}')
            raw = self.window(shard, 8, length)
            self.headers[shard] = digest(raw)
            header = parse(raw)
            meta = header.pop('__metadata__', {}) if isinstance(header, dict) else None
            if not isinstance(meta, dict) or any(not isinstance(v, str) for v in meta.values()):
                raise ValueError(f'invalid header in {shard}')
            ranges = []
            for name, info in header.items():
                if name in result or (mapping is not None and mapping.get(name) != shard):
                    raise ValueError(f'duplicate or incorrectly indexed tensor {name}')
                tensor = _tensor(self, shard, name, info, length + 8)
                ranges.append((tensor.offset, tensor.offset + tensor.nbytes))
                result[name] = tensor
            cursor = length + 8
            for begin, end in sorted(ranges):
                if begin != cursor:
                    raise ValueError(f'gap or overlap in {shard}')
                cursor = end
            if cursor != self.sizes[shard]:
                raise ValueError(f'shard length disagrees with header in {shard}')
        if mapping is not None and mapping.keys() != result.keys():
            raise ValueError('shard index references missing tensors')
        if not result and not allow_empty:
            raise ValueError('no safetensors weights found')
        return result


def _read_json(src):
    raw = src.read(MAX_JSON + 1)
    if hasattr(src, 'headers') and int(src.headers.get('Content-Length', len(raw))) != len(raw):
        raise ValueError('incomplete or oversized Hub metadata')
    if len(raw) > MAX_JSON:
        raise ValueError('metadata exceeds 64 MiB')
    return raw


def digest(raw):
    return hashlib.sha256(raw).hexdigest() if raw is not None else None


@dataclass(frozen=True)
class RawTensor:
    source: Source
    shard: str
    name: str
    shape: tuple
    dtype: str
    offset: int
    nbytes: int

    @property
    def count(self):
        return math.prod(self.shape)

    def read(self, offset, size):
        """Read size bytes relative to this tensor, never crossing the tensor boundary."""
        if min(offset, size) < 0 or offset + size > self.nbytes:
            raise ValueError(f'out-of-bounds read in {self.name}')
        return self.source.window(self.shard, self.offset + offset, size)


def _tensor(source, shard, name, info, base):
    if not name or not isinstance(info, dict):
        raise ValueError('invalid tensor descriptor')
    shape, offsets, dtype = (info.get(k) for k in ('shape', 'data_offsets', 'dtype'))
    if (not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2
            or any(type(i) is not int or i < 0 for i in shape + offsets) or not isinstance(dtype, str)):
        raise ValueError(f'invalid tensor descriptor for {name}')
    dtype = ALIASES.get(dtype.upper(), dtype.upper())
    if dtype not in STORAGE and dtype not in ('F4', 'I4'):
        raise ValueError(f'unsupported dtype for {name}')
    begin, end = offsets
    bits = 4 if dtype in ('F4', 'I4') else 8 * np.dtype(STORAGE[dtype]).itemsize
    if 8 * (end - begin) != math.prod(shape) * bits:
        raise ValueError(f'shape and byte count disagree for {name}')
    return RawTensor(source, shard, name, tuple(shape), dtype, base + begin, end - begin)
