from __future__ import annotations

import abc
import argparse
import concurrent.futures
import datetime as _dt
import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterable, Iterator, List, Optional, Sequence, TypedDict

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Direct CLI invocations get the same credentials as Make/setup.sh. Values
# already exported by the shell take precedence over the local, gitignored file.
load_dotenv(_REPO_ROOT / ".env", override=False)


def _require_env(*keys: str) -> dict[str, str]:
    missing = [key for key in keys if not os.environ.get(key)]
    if missing:
        raise RuntimeError(
            "Missing credentials: "
            + ", ".join(missing)
            + ". Add them to the repo-local .env or export them in the shell."
        )
    return {key: os.environ[key] for key in keys}


class Record(TypedDict, total=False):
    """One audio clip in the unified manifest schema.

    Required at adapter-emit time: ``audio_filepath``, ``dataset``.
    ``audio_filepath`` is absolute on the prep instance and gets rewritten to
    a repo-relative path during the pack step.
    """

    audio_filepath: str
    text: Optional[str]
    duration: Optional[float]
    sample_rate: Optional[int]
    dataset: str
    id: Optional[str]
    speaker_id: Optional[str]
    language: Optional[str]


class DatasetAdapter(abc.ABC):
    """Per-dataset surface: download raw archives, yield unified Records."""

    name: str
    language: str = "bn"

    @abc.abstractmethod
    def download(self, dest_root: Path, workers: int = 1) -> Path:
        """Download raw archives under ``dest_root``.

        Must be idempotent: a second call with the same ``dest_root`` should
        be a no-op (or only re-fetch missing parts). Returns the raw-data
        directory used as input to ``iter_records``.
        """
        ...

    @abc.abstractmethod
    def iter_records(self, raw_dir: Path) -> Iterator[Record]:
        """Yield one ``Record`` per audio clip.

        ``audio_filepath`` should be an absolute path.
        """
        ...


# =========================================================================== #
# Shared helper: HF datasets distributed as parquet with inline audio bytes
# (used by IndicVoices, SUBAK.KO, Shrutilipi, Kathbath)
# =========================================================================== #


def hf_snapshot_download(
    repo_id: str,
    dest_dir: Path,
    allow_patterns: Optional[Sequence[str] | str] = None,
) -> Path:
    """Idempotent snapshot_download into ``dest_dir``.

    huggingface_hub already short-circuits on cache hits, so re-running is
    cheap. We only wrap to consistently pass HF_TOKEN.
    """
    from huggingface_hub import snapshot_download

    dest_dir.mkdir(parents=True, exist_ok=True)

    # A `.download.done` marker is written only after snapshot_download returns
    # cleanly, so its presence means the full snapshot landed. An interrupted
    # download leaves no marker and the next run refetches. (snapshot_download
    # already short-circuits per-file on cache hits, so a re-run is cheap even
    # without the marker — the marker is just an unambiguous "fully done" flag.)
    marker = dest_dir / ".download.done"
    if marker.exists():
        print(f"[hf] {repo_id} already fully downloaded -> {dest_dir!s}")
        return dest_dir

    print(f"[hf] snapshot_download {repo_id} -> {dest_dir!s}")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(dest_dir),
        allow_patterns=allow_patterns,
        token=os.environ.get("HF_TOKEN") or None,
    )
    marker.touch()
    return dest_dir


def iter_parquet_records(
    raw_dir: Path,
    dataset_name: str,
    language: str,
    extract_subdir: str = "extracted",
    glob_patterns: Sequence[str] = ("**/*.parquet",),
) -> Iterator[Record]:
    """Walk parquet files under ``raw_dir``, extract inline audio, yield Records.

    Recognises the standard HF audio-dataset shape where each row has an
    ``audio`` (or ``speech``) column containing ``{"bytes": ..., "path": ...}``.
    Extracted files land in ``<raw_dir>/<extract_subdir>/<id>.<ext>``.
    """
    extract_root = raw_dir / extract_subdir
    extract_root.mkdir(parents=True, exist_ok=True)

    # Once parquet audio has been materialised, this cache is the durable source
    # of manifest metadata. It lets us remove the large parquet shards and makes
    # subsequent manifest builds a cheap JSONL read plus directory walk.
    records_cache = extract_root / ".records.jsonl"
    if records_cache.is_file():
        # The cache is published before cleanup, so leftover shards can only be
        # remnants of an interruption during unlinking and are safe to remove.
        for pattern in glob_patterns:
            for parquet_path in raw_dir.glob(pattern):
                parquet_path.unlink(missing_ok=True)
        with open(records_cache, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
        return

    import pyarrow.parquet as pq

    parquet_files: list[Path] = []
    for pattern in glob_patterns:
        parquet_files.extend(sorted(raw_dir.glob(pattern)))
    # De-dupe while preserving order.
    seen: set[Path] = set()
    parquet_files = [p for p in parquet_files if not (p in seen or seen.add(p))]
    if not parquet_files:
        print(f"[{dataset_name}] no parquet files found under {raw_dir!s}")
        return

    counter = 0
    emitted = 0
    cache_tmp = records_cache.with_suffix(".jsonl.tmp")
    with open(cache_tmp, "w", encoding="utf-8") as cache_file:
        for pf in parquet_files:
            try:
                table = pq.read_table(pf)
            except Exception as e:
                raise RuntimeError(f"[{dataset_name}] failed to read {pf!s}: {e}") from e

            cols = table.column_names
            audio_col = next((c for c in ("audio", "speech", "audio_filepath") if c in cols), None)
            if audio_col is None:
                raise RuntimeError(f"[{dataset_name}] no audio column in {pf!s}; cols={cols}")
            text_col = next(
                (c for c in ("text", "sentence", "transcript", "transcription") if c in cols),
                None,
            )
            id_col = next((c for c in ("id", "file", "path", "utt_id") if c in cols), None)
            spk_col = next(
                (c for c in ("speaker_id", "speaker", "client_id") if c in cols), None
            )

            n = table.num_rows
            # Materialise once to avoid per-cell pyarrow scalar overhead.
            audio_data = table[audio_col].to_pylist()
            text_data = table[text_col].to_pylist() if text_col else [None] * n
            id_data = table[id_col].to_pylist() if id_col else [None] * n
            spk_data = table[spk_col].to_pylist() if spk_col else [None] * n

            for i in range(n):
                counter += 1
                audio_field = audio_data[i]
                audio_bytes: Optional[bytes] = None
                inline_path: Optional[str] = None
                if isinstance(audio_field, dict):
                    b = audio_field.get("bytes")
                    if isinstance(b, (bytes, bytearray)):
                        audio_bytes = bytes(b)
                    p = audio_field.get("path")
                    if isinstance(p, str) and p:
                        inline_path = p
                elif isinstance(audio_field, (bytes, bytearray)):
                    audio_bytes = bytes(audio_field)

                file_id_raw = id_data[i]
                if file_id_raw:
                    file_id = Path(str(file_id_raw)).stem
                elif inline_path:
                    file_id = Path(inline_path).stem
                else:
                    file_id = f"{dataset_name}_{counter:09d}"

                # Pick an extension that matches the inline path when known so
                # downstream torchaudio dispatch isn't confused. Default to .flac
                # (lossless; safe for unknown payload).
                ext = ".flac"
                if inline_path:
                    guess = Path(inline_path).suffix.lower()
                    if guess in (".flac", ".wav", ".mp3", ".ogg", ".opus"):
                        ext = guess

                audio_path = extract_root / f"{file_id}{ext}"
                if not audio_path.exists():
                    if audio_bytes is None:
                        # Some datasets reference a path-on-disk relative to the
                        # parquet's directory rather than inlining bytes.
                        if inline_path:
                            candidate = (pf.parent / inline_path).resolve()
                            if candidate.exists():
                                audio_path = candidate
                            else:
                                continue
                        else:
                            continue
                    else:
                        with open(audio_path, "wb") as f:
                            f.write(audio_bytes)

                text_val = text_data[i]
                text: Optional[str]
                if text_val is None:
                    text = None
                else:
                    text = str(text_val) if text_val != "" else ""

                spk_val = spk_data[i]
                spk: Optional[str] = str(spk_val) if spk_val is not None else None

                rec: Record = {
                    "audio_filepath": str(audio_path),
                    "text": text,
                    "duration": None,
                    "sample_rate": None,
                    "dataset": dataset_name,
                    "id": file_id,
                    "speaker_id": spk,
                    "language": language,
                }
                cache_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                emitted += 1
                yield rec

    if emitted == 0:
        cache_tmp.unlink(missing_ok=True)
        return

    # Publish the cache before deleting source shards. An interruption before
    # os.replace leaves parquet intact; an interruption after it can recover
    # entirely from the cache.
    os.replace(cache_tmp, records_cache)
    for pf in parquet_files:
        pf.unlink(missing_ok=True)
    print(
        f"[{dataset_name}] materialised {emitted}/{counter} rows; "
        f"removed {len(parquet_files)} parquet shard(s)"
    )


# =========================================================================== #
# Adapters
# =========================================================================== #

# OpenSLR-53 is sharded into 10 numeric parts (0-9) plus 6 alphabetic (a-f).
_OPENSLR53_PARTS: tuple = tuple(list(range(10)) + ["a", "b", "c", "d", "e", "f"])
_OPENSLR53_BASE_URL = "https://www.openslr.org/resources/53/asr_bengali_{part}.zip"


class OpenSLR53Adapter(DatasetAdapter):
    name = "openslr53"
    language = "bn"

    def download(self, dest_root: Path, workers: int = 1) -> Path:
        out_dir = dest_root / "OpenSLR53"
        out_dir.mkdir(parents=True, exist_ok=True)

        asr_bengali_dir = out_dir / "asr_bengali"
        asr_bengali_dir.mkdir(parents=True, exist_ok=True)

        # utt_spk_text.tsv is a standalone top-level file (not bundled in any
        # part zip) — fetch it separately, idempotently.
        tsv_path = asr_bengali_dir / "utt_spk_text.tsv"
        if not tsv_path.exists():
            tsv_url = "https://www.openslr.org/resources/53/utt_spk_text.tsv"
            print(f"[openslr53] downloading utt_spk_text.tsv from {tsv_url}")
            urllib.request.urlretrieve(tsv_url, tsv_path)

        # 16 part zips. The zips are deleted after extraction, so their absence
        # can't signal "already done" — we drop a per-part marker instead so a
        # re-run skips the multi-GB refetch (the old code re-downloaded every
        # part on every run). A failed download/extract raises and leaves no
        # marker, so the next run retries just that part.
        def fetch_part(part: object) -> None:
            marker = out_dir / f".part_{part}.done"
            zip_path = out_dir / f"asr_bengali_{part}.zip"
            if marker.exists():
                zip_path.unlink(missing_ok=True)
                return
            url = _OPENSLR53_BASE_URL.format(part=part)
            print(f"[openslr53] downloading part {part} from {url}")
            urllib.request.urlretrieve(url, zip_path)
            print(f"[openslr53] extracting part {part}")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(out_dir)
            zip_path.unlink(missing_ok=True)
            marker.touch()

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(max(1, workers), len(_OPENSLR53_PARTS))
        ) as pool:
            list(pool.map(fetch_part, _OPENSLR53_PARTS))

        return out_dir

    def iter_records(self, raw_dir: Path) -> Iterator[Record]:
        # The upstream zip lays things out as:
        #   raw_dir/asr_bengali/utt_spk_text.tsv
        #   raw_dir/asr_bengali/data/<2char>/<utt>.flac
        # Older instructions used different relative roots; support both.
        base = raw_dir / "asr_bengali"
        tsv = base / "utt_spk_text.tsv"
        data_root = base / "data"
        if not tsv.exists():
            # Some mirrors flatten one level — try raw_dir directly.
            alt_tsv = raw_dir / "utt_spk_text.tsv"
            alt_data = raw_dir / "data"
            if alt_tsv.exists():
                tsv = alt_tsv
                data_root = alt_data
            else:
                print(f"[openslr53] tsv not found under {raw_dir!s}")
                return

        with open(tsv, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                utt_id, spk_id, text = parts[0], parts[1], parts[2]
                # OpenSLR shards utterances into 2-char prefix subfolders.
                subfolder = utt_id[:2]
                audio_path = data_root / subfolder / f"{utt_id}.flac"
                if not audio_path.exists():
                    continue
                rec: Record = {
                    "audio_filepath": str(audio_path),
                    "text": text,
                    "duration": None,
                    "sample_rate": None,
                    "dataset": self.name,
                    "id": utt_id,
                    "speaker_id": spk_id,
                    "language": self.language,
                }
                yield rec


class CommonVoiceBnAdapter(DatasetAdapter):
    """Mozilla Common Voice (Scripted Speech) — Bengali.

    Distributed via the Mozilla Data Collective platform (Common Voice left HF
    in Oct 2025). CC0-licensed, so no per-competition rules acceptance — but you
    DO have to accept the dataset terms once in the MDC web UI, then it needs an
    ``MDC_API_KEY``. We use the documented REST flow (no SDK dependency):
    ``POST /datasets/<id>/download`` with a Bearer token returns a presigned URL
    (valid 12h; rate-limited to 30 requests/day per org), which we stream to a
    tar.gz and extract. On disk it's the standard Common Voice layout:
    ``cv-corpus-*/bn/clips/*.mp3`` plus ``*.tsv`` manifests. For self-supervised
    pretraining we enumerate the ``clips/`` dir directly (every recorded clip —
    ~1M for bn), attaching transcripts/speaker from the validated/invalidated/
    other TSVs where present.
    """

    name = "common_voice_bn"
    language = "bn"

    # Tail of the dataset URL: mozilladatacollective.com/datasets/<id>.
    # This is "Common Voice Scripted Speech 26.0 - Bengali".
    _DATASET_ID = "cmqim44fo00tinr07mbu70eg7"
    # API docs live under a `dev.` host; the production API shares the
    # dataset-page host. We try production first, then dev. Override w/ MDC_API_BASE.
    _API_BASES = (
        "https://mozilladatacollective.com/api",
        "https://dev.mozilladatacollective.com/api",
    )

    def download(self, dest_root: Path, workers: int = 1) -> Path:
        out_dir = dest_root / "common_voice_bn"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Already extracted? (idempotent re-run) — bail before hitting the API,
        # which is rate-limited to 30 presigned-URL requests/day per org.
        if (
            self._find_validated_tsv(out_dir) is not None
            and self._find_clips_dir(out_dir) is not None
        ):
            for pattern in ("*.tar.gz", "*.tgz", "*.zip"):
                for archive in out_dir.glob(pattern):
                    archive.unlink(missing_ok=True)
            print(f"[common_voice_bn] already extracted under {out_dir!s}")
            return out_dir

        import requests

        api_key = _require_env("MDC_API_KEY")["MDC_API_KEY"]
        headers = {"Authorization": f"Bearer {api_key}"}
        bases = (
            [os.environ["MDC_API_BASE"]]
            if os.environ.get("MDC_API_BASE")
            else list(self._API_BASES)
        )

        # 1) Ask MDC for a presigned download URL (counts against the daily cap).
        info = None
        last_err: Exception | None = None
        for base in bases:
            url = f"{base}/datasets/{self._DATASET_ID}/download"
            try:
                print(f"[common_voice_bn] requesting presigned URL: {url}")
                resp = requests.post(url, headers=headers, timeout=60)
                resp.raise_for_status()
                info = resp.json()
                break
            except Exception as e:
                last_err = e
                print(f"[common_voice_bn] {url} failed: {e}")
        if info is None:
            raise RuntimeError(
                "MDC download request failed on all hosts "
                f"(did you accept the dataset terms in the web UI?): {last_err}"
            )

        dl_url = info["downloadUrl"]
        filename = info.get("filename") or "common_voice_bn.tar.gz"
        size_gb = int(info.get("sizeBytes") or 0) >> 30
        tar_path = out_dir / filename

        # 2) Stream the presigned URL to disk (already signed — no auth header).

        print(f"[common_voice_bn] downloading {filename} (~{size_gb} GB)")
        with requests.get(dl_url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(tar_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)

        # 3) Extract the Common Voice tar.gz (cv-corpus-*/bn/...).
        print(f"[common_voice_bn] extracting {tar_path.name}")
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(out_dir)

        if self._find_validated_tsv(out_dir) is None or self._find_clips_dir(out_dir) is None:
            raise RuntimeError(
                "[common_voice_bn] extraction completed without the expected "
                "TSV and clips directory; preserving the archive for inspection"
            )
        (out_dir / ".extract.done").touch()
        tar_path.unlink(missing_ok=True)

        return out_dir

    @staticmethod
    def _find_validated_tsv(raw_dir: Path) -> Path | None:
        # Common Voice nests under cv-corpus-<ver>-<date>/<locale>/; glob for it.
        for name in ("validated.tsv", "train.tsv"):
            hits = sorted(raw_dir.rglob(name))
            if hits:
                return hits[0]
        return None

    @staticmethod
    def _find_clips_dir(raw_dir: Path) -> Path | None:
        """Locate the clips/ dir — flat Kaggle mount (``<root>/clips``) or the
        nested ``cv-corpus-*/<locale>/clips`` layout from the tar extract."""
        direct = raw_dir / "clips"
        if direct.is_dir():
            return direct
        for pat in ("*/clips", "*/*/clips", "*/*/*/clips"):
            for p in raw_dir.glob(pat):
                if p.is_dir():
                    return p
        hits = [p for p in raw_dir.rglob("clips") if p.is_dir()]
        return hits[0] if hits else None

    def iter_records(self, raw_dir: Path) -> Iterator[Record]:
        import pandas as pd

        clips_dir = self._find_clips_dir(raw_dir)
        if clips_dir is None:
            print(f"[common_voice_bn] no clips/ dir under {raw_dir!s}")
            return
        cv_dir = clips_dir.parent

        # Transcripts/speakers, built once as a filename -> (sentence, client)
        # map. Common Voice partitions every recorded clip across validated /
        # invalidated / other (train/dev/test are subsets of validated), so the
        # union of those three carries the metadata for the whole corpus. This
        # is ONLY for metadata — the authoritative clip list is the clips/ dir
        # below, so self-supervised training sees all ~1M clips.
        meta: dict[str, tuple[Optional[str], Optional[str]]] = {}
        for name in ("validated.tsv", "invalidated.tsv", "other.tsv"):
            tsv = cv_dir / name
            if not tsv.exists():
                continue
            try:
                df = pd.read_csv(
                    tsv,
                    sep="\t",
                    low_memory=False,
                    usecols=lambda c: c in ("path", "sentence", "client_id"),
                )
            except Exception as e:
                print(f"[common_voice_bn] failed to read {tsv.name}: {e}")
                continue
            if "path" not in df.columns:
                print(f"[common_voice_bn] {tsv.name}: no 'path' column; skipping")
                continue
            n = len(df)
            paths = df["path"].tolist()
            sents = df["sentence"].tolist() if "sentence" in df.columns else [None] * n
            clients = df["client_id"].tolist() if "client_id" in df.columns else [None] * n
            for fname, sentence, client in zip(paths, sents, clients):
                if fname is None or (isinstance(fname, float) and pd.isna(fname)):
                    continue
                fname = str(fname)
                if fname in meta:
                    continue
                text = (
                    None
                    if sentence is None or (isinstance(sentence, float) and pd.isna(sentence))
                    else str(sentence)
                )
                spk = (
                    None
                    if client is None or (isinstance(client, float) and pd.isna(client))
                    else str(client)
                )
                meta[fname] = (text, spk)

        # Authoritative clip list: every audio file actually present on disk.
        # scandir avoids a per-row exists() check and never references a clip the
        # mount doesn't have.
        emitted = 0
        with os.scandir(clips_dir) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                fname = entry.name
                text, spk = meta.get(fname, (None, None))
                emitted += 1
                yield {
                    "audio_filepath": entry.path,
                    "text": text,
                    "duration": None,
                    "sample_rate": None,
                    "dataset": self.name,
                    "id": Path(fname).stem,
                    "speaker_id": spk,
                    "language": self.language,
                }
        if emitted == 0:
            print(f"[common_voice_bn] clips/ dir is empty: {clips_dir!s}")


def _authenticate_kaggle() -> "object":
    from kaggle.api.kaggle_api_extended import KaggleApi

    # KaggleApi supports KAGGLE_API_TOKEN (KGAT_...), KAGGLE_USERNAME/KAGGLE_KEY,
    # and ~/.kaggle/{kaggle.json,access_token}. Only require the legacy env pair
    # when neither KAGGLE_API_TOKEN nor credential files are present.
    kaggle_dir = Path(
        os.environ.get("KAGGLE_CONFIG_DIR") or (Path.home() / ".kaggle")
    ).expanduser()
    has_cred_file = (
        (kaggle_dir / "kaggle.json").is_file()
        or (kaggle_dir / "access_token").is_file()
        or (Path.home() / ".kaggle" / "kaggle.json").is_file()
        or (Path.home() / ".kaggle" / "access_token").is_file()
    )
    if not os.environ.get("KAGGLE_API_TOKEN") and not has_cred_file:
        _require_env("KAGGLE_USERNAME", "KAGGLE_KEY")
    api = KaggleApi()
    api.authenticate()
    return api


class RegSpeech12Adapter(DatasetAdapter):
    name = "regspeech12"
    language = "bn"

    _SLUG = "mdrezuwanhassan/regspeech12"
    _SPLITS: tuple[str, ...] = ("train", "valid", "test")

    def download(self, dest_root: Path, workers: int = 1) -> Path:
        out_dir = dest_root / "regspeech12"
        out_dir.mkdir(parents=True, exist_ok=True)

        if (out_dir / "train.xlsx").exists():
            for archive in out_dir.glob("*.zip"):
                archive.unlink(missing_ok=True)
            return out_dir

        api = _authenticate_kaggle()
        print(f"[regspeech12] downloading kaggle dataset {self._SLUG}")
        api.dataset_download_files(
            self._SLUG, path=str(out_dir), quiet=False, unzip=False
        )

        zip_name = f"{self._SLUG.split('/')[1]}.zip"
        zip_path = out_dir / zip_name
        if not zip_path.exists():
            zips = sorted(out_dir.glob("*.zip"))
            if not zips:
                raise FileNotFoundError(
                    f"[regspeech12] no zip found in {out_dir!s} after download"
                )
            zip_path = zips[0]

        print(f"[regspeech12] extracting {zip_path.name}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
        zip_path.unlink(missing_ok=True)
        return out_dir

    def iter_records(self, raw_dir: Path) -> Iterator[Record]:
        import pandas as pd

        for split in self._SPLITS:
            xlsx = raw_dir / f"{split}.xlsx"
            audio_root = raw_dir / split
            if not xlsx.exists():
                print(f"[regspeech12] missing {xlsx!s} — skipping split {split}")
                continue
            try:
                df = pd.read_excel(xlsx)
            except Exception as e:
                print(f"[regspeech12] failed to read {xlsx!s}: {e}")
                continue

            cols = list(df.columns)
            # Heuristic column resolution; the original script does the same.
            id_candidates = ["id", "file_name", "filename", "audio", "path", cols[0]]
            text_candidates = [
                "sentence",
                "text",
                "transcript",
                "transcription",
                cols[1] if len(cols) > 1 else cols[0],
            ]
            id_col = next((c for c in id_candidates if c in df.columns), cols[0])
            text_col = next(
                (c for c in text_candidates if c in df.columns),
                cols[1] if len(cols) > 1 else cols[0],
            )

            for _, row in df.iterrows():
                file_id = str(row[id_col])
                text = str(row[text_col]) if row[text_col] is not None else None

                audio_path = audio_root / file_id
                if not audio_path.exists():
                    found = None
                    for ext in (".wav", ".mp3", ".flac"):
                        candidate = audio_root / f"{file_id}{ext}"
                        if candidate.exists():
                            found = candidate
                            break
                    if found is None:
                        continue
                    audio_path = found

                rec: Record = {
                    "audio_filepath": str(audio_path),
                    "text": text,
                    "duration": None,
                    "sample_rate": None,
                    "dataset": self.name,
                    "id": file_id,
                    "speaker_id": None,
                    "language": self.language,
                }
                yield rec


class BengaliAISpeechAdapter(DatasetAdapter):
    """Bengali.AI Speech Recognition — the Kaggle ``bengaliai-speech``
    competition train set (~1200 h of read + spontaneous Bengali speech,
    963k mp3 clips, ~26 GB).

    This is a Kaggle *competition* (not a dataset), so you must accept the
    rules once at kaggle.com/competitions/bengaliai-speech before the API
    will serve the files; otherwise the download 403s. Layout after unzip:
    ``train.csv`` (columns ``id,sentence,split``) + ``train_mp3s/<id>.mp3``.
    We emit every labeled row; the competition's own train/valid split is
    ignored since pack does its own train/val partition.
    """

    name = "bengaliai_speech"
    language = "bn"

    _COMPETITION = "bengaliai-speech"

    def download(self, dest_root: Path, workers: int = 1) -> Path:
        # Folder matches the competition slug so an existing manual download
        # (e.g. data/bengaliai-speech) is reused when --data-root points at it.
        out_dir = dest_root / self._COMPETITION
        out_dir.mkdir(parents=True, exist_ok=True)

        marker = out_dir / ".extract.done"
        if marker.exists() and (out_dir / "train.csv").exists() and (out_dir / "train_mp3s").is_dir():
            for archive in out_dir.glob("*.zip"):
                archive.unlink(missing_ok=True)
            print(f"[bengaliai_speech] already extracted under {out_dir!s}")
            return out_dir

        zip_path = out_dir / f"{self._COMPETITION}.zip"
        if not zip_path.exists():
            zips = sorted(out_dir.glob("*.zip"))
            if zips:
                zip_path = zips[0]
            else:
                api = _authenticate_kaggle()
                print(f"[bengaliai_speech] downloading kaggle competition {self._COMPETITION}")
                api.competition_download_files(self._COMPETITION, path=str(out_dir), quiet=False)
                if not zip_path.exists():
                    zips = sorted(out_dir.glob("*.zip"))
                    if not zips:
                        raise FileNotFoundError(
                            f"[bengaliai_speech] no zip found in {out_dir!s} after download "
                            f"(did you accept the competition rules at "
                            f"kaggle.com/competitions/{self._COMPETITION}?)"
                        )
                    zip_path = zips[0]

        print(
            f"[bengaliai_speech] extracting train.csv + train_mp3s from {zip_path.name} "
            f"({zip_path.stat().st_size >> 30} GB)"
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [
                m for m in zf.namelist()
                if m == "train.csv" or m.startswith("train_mp3s/")
            ]
            if not members:
                zf.extractall(out_dir)
            else:
                zf.extractall(out_dir, members=members)
        marker.write_text("ok\n", encoding="utf-8")
        zip_path.unlink(missing_ok=True)
        return out_dir

    def iter_records(self, raw_dir: Path) -> Iterator[Record]:
        import pandas as pd

        csv = raw_dir / "train.csv"
        clips_dir = raw_dir / "train_mp3s"
        if not csv.exists():
            print(f"[bengaliai_speech] missing {csv!s}")
            return
        if not clips_dir.is_dir():
            print(f"[bengaliai_speech] missing {clips_dir!s}")
            return

        df = pd.read_csv(csv)
        if "id" not in df.columns or "sentence" not in df.columns:
            print(f"[bengaliai_speech] unexpected csv columns: {list(df.columns)}")
            return

        meta_by_id: dict[str, Optional[str]] = {}
        for raw_id, sentence in zip(df["id"].tolist(), df["sentence"].tolist()):
            if isinstance(raw_id, str):
                file_id = raw_id
            elif raw_id is None or pd.isna(raw_id):
                continue
            else:
                file_id = str(raw_id)

            if isinstance(sentence, str):
                text: Optional[str] = sentence
            elif sentence is None or pd.isna(sentence):
                text = None
            else:
                text = str(sentence)
            meta_by_id[file_id] = text

        emitted = 0
        with os.scandir(clips_dir) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                fname = entry.name
                if not fname.lower().endswith(".mp3"):
                    continue
                file_id = fname[:-4]
                if file_id not in meta_by_id:
                    continue
                try:
                    if entry.stat().st_size < 1024:
                        continue
                except OSError:
                    continue
                emitted += 1
                yield {
                    "audio_filepath": entry.path,
                    "text": meta_by_id[file_id],
                    "duration": None,
                    "sample_rate": None,
                    "dataset": self.name,
                    "id": file_id,
                    "speaker_id": None,
                    "language": self.language,
                }
        if emitted == 0:
            print(f"[bengaliai_speech] no valid labeled mp3 clips under {clips_dir!s}")


class IndicVoicesAdapter(DatasetAdapter):
    name = "indicvoices"
    language = "bn"

    _REPO_ID = "ai4bharat/indicvoices_r"

    def download(self, dest_root: Path, workers: int = 1) -> Path:
        out_dir = dest_root / "indicvoices"
        hf_snapshot_download(self._REPO_ID, out_dir, allow_patterns="Bengali/*")
        return out_dir

    def iter_records(self, raw_dir: Path) -> Iterator[Record]:
        extract_dir = raw_dir / "extracted"
        metadata_file = extract_dir / ".metadata.jsonl"

        if extract_dir.is_dir() and metadata_file.is_file():
            metadata: dict[str, dict[str, Any]] = {}
            with open(metadata_file) as f:
                for line in f:
                    m = json.loads(line)
                    metadata[m["id"]] = m

            for ap in sorted(extract_dir.iterdir()):
                if not ap.is_file():
                    continue
                if ap.suffix.lower() not in (".wav", ".flac", ".mp3", ".ogg", ".opus"):
                    continue
                file_id = ap.stem
                m = metadata.get(file_id, {})
                yield {
                    "audio_filepath": str(ap),
                    "text": m.get("text"),
                    "duration": m.get("duration"),
                    "sample_rate": m.get("sample_rate"),
                    "dataset": self.name,
                    "id": file_id,
                    "speaker_id": m.get("speaker_id"),
                    "language": self.language,
                }
            return

        recs = list(
            iter_parquet_records(
                raw_dir=raw_dir,
                dataset_name=self.name,
                language=self.language,
                glob_patterns=("Bengali/**/*.parquet", "**/*.parquet"),
            )
        )

        extract_dir.mkdir(parents=True, exist_ok=True)
        with open(metadata_file, "w") as f:
            for rec in recs:
                f.write(
                    json.dumps(
                        {
                            "id": rec["id"],
                            "text": rec["text"],
                            "speaker_id": rec["speaker_id"],
                            "duration": rec["duration"],
                            "sample_rate": rec["sample_rate"],
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )

        yield from recs


class SubakKoAdapter(DatasetAdapter):
    name = "subak_ko"
    language = "bn"

    _REPO_ID = "SUST-CSE-Speech/SUBAK.KO"

    def download(self, dest_root: Path, workers: int = 1) -> Path:
        out_dir = dest_root / "subak_ko"
        # Only fetch the parquet shards we actually use; the repo also has a
        # large unused zip under `Data/` (23.3 GB) that we don't need.
        hf_snapshot_download(
            self._REPO_ID, out_dir, allow_patterns=["data/*.parquet"]
        )
        return out_dir

    def iter_records(self, raw_dir: Path) -> Iterator[Record]:
        yield from iter_parquet_records(
            raw_dir=raw_dir,
            dataset_name=self.name,
            language=self.language,
        )


class ShrutilipiAdapter(DatasetAdapter):
    name = "shrutilipi"
    language = "bn"

    _REPO_ID = "ai4bharat/Shrutilipi"

    def download(self, dest_root: Path, workers: int = 1) -> Path:
        out_dir = dest_root / "shrutilipi"
        # Bengali subset lives under `bengali/` as flat train-*.parquet shards.
        hf_snapshot_download(self._REPO_ID, out_dir, allow_patterns="bengali/*")
        return out_dir

    def iter_records(self, raw_dir: Path) -> Iterator[Record]:
        yield from iter_parquet_records(
            raw_dir=raw_dir,
            dataset_name=self.name,
            language=self.language,
            glob_patterns=("bengali/*.parquet", "bengali/**/*.parquet", "**/*.parquet"),
        )


class KathbathAdapter(DatasetAdapter):
    """Bengali eval/probe corpus (valid-* shards). To keep it as a held-out
    eval set, exclude it from pretraining ``--datasets``; that's why it's
    left out of the Makefile default. It remains registered here so it can
    still be downloaded explicitly via ``DATASETS=kathbath``.
    """

    name = "kathbath"
    language = "bn"

    _REPO_ID = "ai4bharat/Kathbath"

    def download(self, dest_root: Path, workers: int = 1) -> Path:
        out_dir = dest_root / "kathbath"
        # Bengali subset is under `bengali/` as flat shards; no test split
        # exists, so use valid-* as the held-out probe/eval set.
        hf_snapshot_download(
            self._REPO_ID,
            out_dir,
            allow_patterns=["bengali/valid-*.parquet"],
        )
        return out_dir

    def iter_records(self, raw_dir: Path) -> Iterator[Record]:
        yield from iter_parquet_records(
            raw_dir=raw_dir,
            dataset_name=self.name,
            language=self.language,
            glob_patterns=(
                "bengali/valid-*.parquet",
                "bengali/**/valid-*.parquet",
            ),
        )


# --- registry -------------------------------------------------------------- #

REGISTRY: dict[str, type[DatasetAdapter]] = {
    "openslr53": OpenSLR53Adapter,
    "common_voice_bn": CommonVoiceBnAdapter,
    "bengaliai_speech": BengaliAISpeechAdapter,
    "regspeech12": RegSpeech12Adapter,
    "indicvoices": IndicVoicesAdapter,
    "subak_ko": SubakKoAdapter,
    "shrutilipi": ShrutilipiAdapter,
    "kathbath": KathbathAdapter,
}


def get_adapter(name: str) -> DatasetAdapter:
    if name not in REGISTRY:
        raise ValueError(f"Unknown dataset {name!r}. Available: {sorted(REGISTRY)}")
    return REGISTRY[name]()


def _per_dataset_split(
    records: list[Record], val_pct: float, rng: random.Random
) -> tuple[list[Record], list[Record]]:
    """Split per ``dataset`` so every source contributes to both splits."""
    by_ds: dict[str, list[Record]] = {}
    for r in records:
        by_ds.setdefault(r["dataset"], []).append(r)

    train: list[Record] = []
    val: list[Record] = []
    for ds, rows in by_ds.items():
        rng.shuffle(rows)
        n = len(rows)
        if n == 0:
            continue
        n_val = max(1, int(round(n * val_pct))) if n > 1 else 0
        val.extend(rows[:n_val])
        train.extend(rows[n_val:])
    return train, val


def _write_jsonl(path: Path, rows: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def build_manifests_only(
    adapters_with_dirs: list[tuple[DatasetAdapter, Path]],
    out_dir: Path,
    val_pct: float = 0.05,
    seed: int = 42,
    workers: int = 1,
) -> dict[str, Any]:
    """Walk attached raw datasets and write ``train.jsonl`` / ``val.jsonl`` with
    ABSOLUTE audio paths — no transcode, no copy.

    Each adapter's ``iter_records`` runs against its already-mounted raw dir, so
    the rows point straight at the read-only source.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prepared: list[tuple[DatasetAdapter, Path]] = []
    for adapter, raw_dir in adapters_with_dirs:
        raw_dir = Path(raw_dir).resolve()
        if not raw_dir.exists():
            raise SystemExit(
                f"[manifest] raw dir for {adapter.name} does not exist: {raw_dir}"
            )
        prepared.append((adapter, raw_dir))

    def collect(pair: tuple[DatasetAdapter, Path]) -> list[Record]:
        adapter, raw_dir = pair
        print(f"[manifest] {adapter.name}: iterating records from {raw_dir}")
        recs = list(adapter.iter_records(raw_dir))
        for r in recs:
            r["dataset"] = adapter.name
            p = r.get("audio_filepath")
            if p:
                r["audio_filepath"] = str(Path(p).resolve())
        print(f"[manifest]   {adapter.name}: {len(recs)} records")
        if not recs:
            listing = (
                sorted(p.name for p in raw_dir.iterdir())[:25]
                if raw_dir.is_dir()
                else []
            )
            print(
                f"[manifest]   WARNING: 0 records for {adapter.name}. "
                f"Top-level of {raw_dir}: {listing}"
            )
        return recs

    max_workers = min(max(1, workers), len(prepared)) if prepared else 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        record_groups = list(pool.map(collect, prepared))

    raw_counts = {
        adapter.name: len(recs)
        for (adapter, _), recs in zip(prepared, record_groups)
    }
    all_records = [record for records in record_groups for record in records]

    if not all_records:
        raise SystemExit("[manifest] no records from any adapter — check --map paths.")

    rng = random.Random(seed)
    rng.shuffle(all_records)
    train_rows, val_rows = _per_dataset_split(all_records, val_pct, rng)
    print(f"[manifest] split: {len(train_rows)} train / {len(val_rows)} val")

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(2, max(1, workers))) as pool:
        writes = (
            pool.submit(_write_jsonl, out_dir / "train.jsonl", train_rows),
            pool.submit(_write_jsonl, out_dir / "val.jsonl", val_rows),
        )
        for write in writes:
            write.result()

    meta: dict[str, Any] = {
        "timestamp": _dt.datetime.utcnow().isoformat() + "Z",
        "mode": "manifest_only",
        "sources": {a.name: str(d) for a, d in prepared},
        "raw_counts": raw_counts,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "val_pct": float(val_pct),
        "seed": int(seed),
        "workers": int(workers),
    }
    import yaml

    (out_dir / "build_meta.yaml").write_text(
        yaml.safe_dump(meta, sort_keys=False), encoding="utf-8"
    )
    print(f"[manifest] done. manifests in: {out_dir}")
    return meta


# =========================================================================== #
# CLI
# =========================================================================== #

_DEFAULT_HF_REPO = "aryanrahman/clae-bengali"
_DEFAULT_CKPT_REPO = "aryanrahman/clae-bengali-encoder"


def _data_root(arg: str | None) -> Path:
    # Default: a gitignored `datasets/` folder at the repo root, created on demand.
    return Path(arg or os.environ.get("DATA_ROOT") or (_REPO_ROOT / "datasets"))


def _parse_datasets(s: str | None) -> List[str]:
    """Comma-separated list of adapter names; empty/None -> all registered."""
    if not s:
        return sorted(REGISTRY)
    out = [x.strip() for x in s.split(",") if x.strip()]
    for name in out:
        if name not in REGISTRY:
            raise SystemExit(f"Unknown dataset {name!r}. Available: {sorted(REGISTRY)}")
    return out


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _default_workers() -> int:
    configured = os.environ.get("HOUSEKEEPING_WORKERS")
    if configured:
        return _positive_int(configured)
    return min(4, os.cpu_count() or 1)


def _download_adapters(
    names: list[str], root: Path, workers: int
) -> list[tuple[DatasetAdapter, Path]]:
    """Download datasets concurrently while keeping total fan-out bounded."""
    adapters = [get_adapter(name) for name in names]
    outer_workers = min(max(1, workers), len(adapters)) if adapters else 1
    inner_workers = max(1, workers // outer_workers)

    def download(adapter: DatasetAdapter) -> tuple[DatasetAdapter, Path]:
        print(f"[housekeeping] download: {adapter.name} -> {root}")
        return adapter, adapter.download(root, workers=inner_workers)

    with concurrent.futures.ThreadPoolExecutor(max_workers=outer_workers) as pool:
        return list(pool.map(download, adapters))


class _LimitedAdapter(DatasetAdapter):
    """Wrap an adapter to cap ``iter_records`` at ``limit`` rows (smoke testing)."""

    def __init__(self, inner: DatasetAdapter, limit: int) -> None:
        self._inner = inner
        self._limit = int(limit)
        self.name = inner.name
        self.language = inner.language

    def download(self, dest_root: Path, workers: int = 1) -> Path:
        return self._inner.download(dest_root, workers=workers)

    def iter_records(self, raw_dir: Path) -> Iterator[Record]:
        return itertools.islice(self._inner.iter_records(raw_dir), self._limit)


def _build_adapters(names: List[str], limit: int | None) -> List[DatasetAdapter]:
    adapters: List[DatasetAdapter] = [get_adapter(n) for n in names]
    if limit is not None and limit > 0:
        adapters = [_LimitedAdapter(a, limit) for a in adapters]
    return adapters


# --- download -------------------------------------------------------------- #


def _add_download(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--datasets",
        default=None,
        help="Comma-separated adapter names. Default: all registered.",
    )
    p.add_argument(
        "--data-root",
        default=None,
        help="Root for raw archives. Default: $DATA_ROOT env.",
    )
    p.add_argument(
        "--workers",
        type=_positive_int,
        default=_default_workers(),
        help="Maximum concurrent dataset/shard jobs (default: $HOUSEKEEPING_WORKERS or 4).",
    )
    p.set_defaults(func=_run_download)


def _run_download(args: argparse.Namespace) -> None:
    names = _parse_datasets(args.datasets)
    root = _data_root(args.data_root)
    root.mkdir(parents=True, exist_ok=True)
    _download_adapters(names, root, args.workers)


# --- make-manifests (manifest-only build over attached raw datasets) ------- #


def _add_make_manifests(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--map",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Adapter name = its mounted raw dir. Repeatable. e.g. "
        "--map regspeech12=/kaggle/input/regspeech12 "
        "--map common_voice_bn=/kaggle/input/common-voice-24-bn",
    )
    p.add_argument(
        "--data-root",
        default=None,
        help="Root for downloaded raw archives (used with --datasets instead of --map).",
    )
    p.add_argument(
        "--datasets",
        default=None,
        help="Comma-separated adapter names (used with --data-root). Default: all registered.",
    )
    p.add_argument(
        "--out-dir",
        required=True,
        help="Where to write train.jsonl / val.jsonl (e.g. /kaggle/working/manifests).",
    )
    p.add_argument("--val-pct", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--workers",
        type=_positive_int,
        default=_default_workers(),
        help="Maximum concurrent download/manifest jobs (default: $HOUSEKEEPING_WORKERS or 4).",
    )
    p.set_defaults(func=_run_make_manifests)


def _run_make_manifests(args: argparse.Namespace) -> None:
    if args.data_root:
        names = _parse_datasets(args.datasets)
        root = Path(args.data_root)
        root.mkdir(parents=True, exist_ok=True)
        pairs = _download_adapters(names, root, args.workers)
    elif args.map:
        pairs = []
        for m in args.map:
            if "=" not in m:
                raise SystemExit(f"--map must be NAME=PATH, got: {m!r}")
            name, path = m.split("=", 1)
            pairs.append((get_adapter(name), Path(path)))
    else:
        raise SystemExit("Either --data-root or --map NAME=PATH is required.")
    print(f"[housekeeping] make-manifests: {[a.name for a, _ in pairs]} -> {args.out_dir}")
    build_manifests_only(
        adapters_with_dirs=pairs,
        out_dir=Path(args.out_dir),
        val_pct=args.val_pct,
        seed=args.seed,
        workers=args.workers,
    )


# --- HF checkpoint naming helpers ------------------------------------------ #


_STEP_TS_RE = re.compile(
    r"(?:^|[-_])step[-_](\d+)(?:[-_](\d{8}_\d{6}))?\.pt$"
)


def _sanitize_hf_segment(value: str) -> str:
    """Normalize a config/run identifier into a safe HF Hub path segment."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip().strip("/"))
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-.")
    return cleaned


def format_checkpoint_prefix(
    config_name: str | None = None,
    run_id: str | None = None,
) -> str:
    """Return the per-experiment HF subdirectory (``<config>/<run_id>``)."""
    cfg_slug = _sanitize_hf_segment(Path(config_name).stem) if config_name else ""
    run_slug = _sanitize_hf_segment(run_id) if run_id else ""
    if cfg_slug and run_slug and cfg_slug != run_slug:
        return f"{cfg_slug}/{run_slug}"
    return cfg_slug or run_slug


def format_checkpoint_upload_name(
    config_name: str | None,
    run_id: str | None,
    step: object,
    timestamp: str | None = None,
) -> tuple[str, str]:
    """Build a non-overwriting ``(path_in_repo, filename)`` for a HF upload.

    Example:
      ``("colab_10k_v2/v2-50hz-vocos-visreg-10k",
         "colab_10k_v2-v2-50hz-vocos-visreg-10k-step-001000-20261202_034000.pt")``
    """
    cfg_slug = _sanitize_hf_segment(Path(config_name).stem) if config_name else ""
    run_slug = _sanitize_hf_segment(run_id) if run_id else ""
    path_in_repo = format_checkpoint_prefix(config_name=config_name, run_id=run_id)

    try:
        step_tag = f"step-{int(step):06d}"
    except (TypeError, ValueError):
        step_slug = _sanitize_hf_segment(str(step)) or "unknown"
        step_tag = f"step-{step_slug}"

    ts = (
        _sanitize_hf_segment(timestamp)
        if timestamp
        else _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    )

    parts: list[str] = []
    for p in (cfg_slug, run_slug):
        if p and p not in parts:
            parts.append(p)
    if not parts:
        parts = ["clae"]
    filename = f"{'-'.join(parts)}-{step_tag}-{ts}.pt"
    return path_in_repo, filename


def _checkpoint_sort_key(repo_path: str) -> tuple[int, int, str, str]:
    """Rank remote checkpoint files by highest step, then latest UTC timestamp."""
    m = _STEP_TS_RE.search(Path(repo_path).name)
    if m:
        return (1, int(m.group(1)), m.group(2) or "", repo_path)
    return (0, -1, "", repo_path)


# --- fetch-checkpoint ------------------------------------------------------ #


def fetch_checkpoint(
    repo_id: str,
    dest: Path,
    filename: str | None = None,
    *,
    prefix: str | None = None,
    config_name: str | None = None,
    run_id: str | None = None,
) -> Optional[Path]:
    """Download a checkpoint from a HF model repo to ``dest``.

    When ``filename`` is omitted (or ``"latest"``) and ``prefix`` or
    ``config_name``/``run_id`` is provided, lists ``<prefix>/*.pt`` in the repo
    and downloads the checkpoint with the highest step (tie-breaking by latest
    timestamp). When none of those are provided, falls back to ``last.pt``.

    Returns the local path, or ``None`` if the repo or file doesn't exist yet
    (the first session, before any checkpoint has been published) — the caller
    then starts training fresh instead of resuming.
    """
    from huggingface_hub import HfApi, hf_hub_download

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")

    if filename and filename != "latest":
        target_filename = filename
    else:
        resolved_prefix = (
            prefix.strip("/")
            if prefix
            else format_checkpoint_prefix(config_name=config_name, run_id=run_id)
        )
        if resolved_prefix:
            try:
                files = HfApi(token=token).list_repo_files(
                    repo_id=repo_id, repo_type="model"
                )
            except Exception:
                print(
                    f"[fetch-ckpt] {repo_id}:{resolved_prefix}/ unavailable — starting fresh."
                )
                return None
            matches = [
                f
                for f in files
                if f.startswith(f"{resolved_prefix}/") and f.endswith(".pt")
            ]
            if not matches:
                print(
                    f"[fetch-ckpt] no checkpoint under {repo_id}:{resolved_prefix}/ — starting fresh."
                )
                return None
            target_filename = max(matches, key=_checkpoint_sort_key)
        else:
            target_filename = "last.pt"

    try:
        local = hf_hub_download(
            repo_id=repo_id,
            repo_type="model",
            filename=target_filename,
            token=token,
        )
    except Exception:
        print(f"[fetch-ckpt] {repo_id}:{target_filename} unavailable — starting fresh.")
        return None

    import shutil

    shutil.copyfile(local, dest)
    print(f"[fetch-ckpt] {repo_id}:{target_filename} -> {dest}")
    return dest


def _add_fetch_checkpoint(p: argparse.ArgumentParser) -> None:
    p.add_argument("--repo-id", default=None, help="Default: $HF_MODEL_REPO env.")
    p.add_argument(
        "--dest", required=True, help="Local path to write the checkpoint to."
    )
    p.add_argument(
        "--filename",
        default=None,
        help="Exact file path in repo (default: latest under --prefix/--config-name/--run-id, else last.pt).",
    )
    p.add_argument(
        "--prefix",
        default=None,
        help="HF subdirectory prefix to search for the latest step checkpoint.",
    )
    p.add_argument(
        "--config-name",
        default=None,
        help="Training config path or stem used to derive the HF subdirectory prefix.",
    )
    p.add_argument(
        "--run-id",
        default=None,
        help="Run ID used to derive the HF subdirectory prefix.",
    )
    p.set_defaults(func=_run_fetch_checkpoint)


def _run_fetch_checkpoint(args: argparse.Namespace) -> None:
    repo_id = args.repo_id or os.environ.get("HF_MODEL_REPO", _DEFAULT_CKPT_REPO)
    print(f"[housekeeping] fetch-checkpoint: {repo_id} -> {args.dest}")
    fetch_checkpoint(
        repo_id=repo_id,
        dest=Path(args.dest),
        filename=args.filename,
        prefix=args.prefix,
        config_name=args.config_name,
        run_id=args.run_id,
    )


# --- publish-checkpoint ---------------------------------------------------- #


def _render_model_card(
    repo_id: str,
    step: object,
    cfg_yaml: str,
    ckpt_filename: str = "last.pt",
) -> str:
    """Compose a minimal HF model card README with YAML front matter."""
    wandb_project = os.environ.get("WANDB_PROJECT", "")
    wandb_line = f"- W&B project: `{wandb_project}`\n" if wandb_project else ""
    return (
        "---\n"
        "language:\n"
        "- bn\n"
        "license: other\n"
        "library_name: pytorch\n"
        "tags:\n"
        "- audio\n"
        "- self-supervised\n"
        "- bengali\n"
        "- conformer\n"
        "- lejepa\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        "Continuous latent autoencoder for Bengali speech.\n\n"
        "## Architecture\n\n"
        "- Encoder: Conformer\n"
        "- Self-supervised objective: LeJEPA\n"
        "- Reconstruction loss: multi-resolution STFT\n\n"
        "## Training\n\n"
        f"- Step: `{step}`\n"
        f"- Checkpoint: `{ckpt_filename}`\n"
        f"{wandb_line}"
        "\n"
        "## Config\n\n"
        "```yaml\n"
        f"{cfg_yaml}"
        "```\n\n"
        "## How to load\n\n"
        "```python\n"
        "import torch\n"
        f"ckpt = torch.load('{ckpt_filename}', map_location='cpu')\n"
        "state_dict = ckpt['model']\n"
        "cfg = ckpt['cfg']\n"
        "```\n"
    )


def publish_checkpoint(
    ckpt_path: Path,
    repo_id: str,
    commit_message: str | None = None,
    private: bool = True,
    *,
    step: object | None = None,
    cfg_dict: dict[str, Any] | None = None,
    config_name: str | None = None,
    run_id: str | None = None,
    remote_filename: str | None = None,
    path_in_repo: str | None = None,
    timestamp: str | None = None,
) -> str:
    """Push a uniquely named checkpoint + model card + ``config.yaml`` to HF Hub.

    By default uploads to ``<config>/<run_id>/<config>-<run_id>-step-<N>-<UTC>.pt``
    so neither earlier steps nor other config experiments are ever overwritten.
    """
    import yaml
    from huggingface_hub import HfApi

    ckpt_path = Path(ckpt_path)
    tok = os.environ["HF_TOKEN"]

    api = HfApi(token=tok)
    print(f"[publish] ensuring model repository exists: {repo_id}", flush=True)
    api.create_repo(
        repo_id=repo_id, repo_type="model", exist_ok=True, private=private
    )

    if step is not None and cfg_dict is not None:
        resolved_step: object = step
        resolved_cfg: dict[str, Any] = cfg_dict
        cfg_yaml = yaml.safe_dump(resolved_cfg, sort_keys=False)
    else:
        import torch

        print(f"[publish] reading checkpoint: {ckpt_path}", flush=True)
        ckpt = torch.load(str(ckpt_path), map_location="cpu")
        resolved_step = step if step is not None else ckpt.get("step", "?")
        resolved_cfg = cfg_dict if cfg_dict is not None else ckpt.get("cfg", {})
        cfg_yaml = yaml.safe_dump(resolved_cfg, sort_keys=False)

    cfg_run_id = (
        resolved_cfg.get("run", {}).get("run_id")
        if isinstance(resolved_cfg, dict) and isinstance(resolved_cfg.get("run"), dict)
        else None
    )
    resolved_run_id = run_id or (str(cfg_run_id) if cfg_run_id else None)
    default_path_in_repo, default_filename = format_checkpoint_upload_name(
        config_name=config_name,
        run_id=resolved_run_id,
        step=resolved_step,
        timestamp=timestamp,
    )
    resolved_path_in_repo = (
        path_in_repo.strip("/") if path_in_repo is not None else default_path_in_repo
    )
    resolved_filename = (
        _sanitize_hf_segment(remote_filename) if remote_filename else default_filename
    )
    if not resolved_filename.endswith(".pt"):
        resolved_filename = f"{resolved_filename}.pt"
    remote_rel = (
        f"{resolved_path_in_repo}/{resolved_filename}"
        if resolved_path_in_repo
        else resolved_filename
    )

    try:
        git_hash = (
            subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
        )
    except Exception:
        git_hash = "unknown"
    msg = commit_message or f"publish {remote_rel} step={resolved_step} git={git_hash}"
    print(f"[publish] uploading {ckpt_path} -> {repo_id}:{remote_rel} ({msg})", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        readme_path = tmp_dir / "README.md"
        readme_path.write_text(
            _render_model_card(
                repo_id, resolved_step, cfg_yaml, ckpt_filename=resolved_filename
            ),
            encoding="utf-8",
        )
        config_path = tmp_dir / "config.yaml"
        config_path.write_text(cfg_yaml, encoding="utf-8")
        # Symlink (or copy fallback) checkpoint into temp upload folder so all 3
        # files land in a single atomic HF commit.
        staged_ckpt = tmp_dir / resolved_filename
        try:
            staged_ckpt.symlink_to(ckpt_path.resolve())
        except OSError:
            import shutil

            shutil.copyfile(ckpt_path, staged_ckpt)

        print(
            f"[publish] uploading {remote_rel} ({ckpt_path.stat().st_size / (1024**3):.2f} GiB) + README.md + config.yaml",
            flush=True,
        )
        upload_kwargs: dict[str, Any] = {
            "folder_path": str(tmp_dir),
            "repo_id": repo_id,
            "repo_type": "model",
            "commit_message": msg,
        }
        if resolved_path_in_repo:
            upload_kwargs["path_in_repo"] = resolved_path_in_repo
        api.upload_folder(**upload_kwargs)
        print("[publish] upload complete", flush=True)

    url = f"https://huggingface.co/{repo_id}"
    print(f"[publish] done: {url} ({remote_rel})", flush=True)
    return url


def _add_publish_checkpoint(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ckpt", required=True, help="Path to local checkpoint (.pt)")
    p.add_argument(
        "--repo-id", default=None, help="Default: $HF_MODEL_REPO env."
    )
    p.add_argument(
        "--config-name",
        default=None,
        help="Config path or stem included in the remote folder and filename.",
    )
    p.add_argument(
        "--run-id",
        default=None,
        help="Run ID included in the remote folder and filename.",
    )
    p.add_argument(
        "--path-in-repo",
        default=None,
        help="Override HF subdirectory (empty string for repo root).",
    )
    p.add_argument(
        "--remote-name",
        default=None,
        help="Override remote checkpoint filename instead of auto step+timestamp naming.",
    )
    p.add_argument(
        "--public",
        action="store_true",
        help="Create the repo as public (default: private).",
    )
    p.add_argument("--commit-message", default=None)
    p.set_defaults(func=_run_publish_checkpoint)


def _run_publish_checkpoint(args: argparse.Namespace) -> None:
    repo_id = args.repo_id or os.environ.get(
        "HF_MODEL_REPO", _DEFAULT_CKPT_REPO
    )
    print(f"[housekeeping] publish-checkpoint: {args.ckpt} -> {repo_id}")
    publish_checkpoint(
        ckpt_path=Path(args.ckpt),
        repo_id=repo_id,
        commit_message=args.commit_message,
        private=not args.public,
        config_name=args.config_name,
        run_id=args.run_id,
        remote_filename=args.remote_name,
        path_in_repo=args.path_in_repo,
    )


# --- dispatch -------------------------------------------------------------- #


def main() -> None:
    ap = argparse.ArgumentParser(prog="housekeeping.py")
    sub = ap.add_subparsers(dest="command", required=True)

    _add_download(sub.add_parser("download", help="Download raw archives."))
    _add_make_manifests(
        sub.add_parser(
            "make-manifests",
            help="Write train/val manifests over attached raw datasets (no transcode).",
        )
    )
    _add_publish_checkpoint(
        sub.add_parser("publish-checkpoint", help="Upload a checkpoint to HF Hub.")
    )
    _add_fetch_checkpoint(
        sub.add_parser("fetch-checkpoint", help="Download a checkpoint from HF Hub.")
    )

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
