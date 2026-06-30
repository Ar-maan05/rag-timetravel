"""
rag_timetravel.core.storage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Helpers for pointing the LanceDB index at an object store (S3, GCS, Azure).

LanceDB already speaks object stores natively: ``connect_async("s3://bucket/db")``
opens a dataset whose versioned manifests live in the bucket. Because
rag-timetravel's whole time-travel model is built on LanceDB's native dataset
versions, *checkout / replay works unchanged on cloud storage* - a historical
version is just an older manifest in the same bucket. This module only handles
the plumbing: detecting object-store URIs and assembling ``storage_options``
(credentials, region, endpoint) from explicit args + environment.

The SQLite event log stays local (object stores aren't POSIX filesystems);
the index is what goes to the cloud. ``RAGPipeline.create(..., index_uri=...)``
lets you split the two.

Recognised schemes
------------------
    s3://, s3a://       Amazon S3 (and S3-compatible: MinIO, R2, ...)
    gs://, gcs://       Google Cloud Storage
    az://, abfs://,     Azure Blob / ADLS
    abfss://
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from urllib.parse import urlparse

_OBJECT_STORE_SCHEMES = {
    "s3",
    "s3a",
    "gs",
    "gcs",
    "az",
    "abfs",
    "abfss",
}

# Environment variables forwarded into storage_options when present. LanceDB /
# object_store accept lowercase keys; we normalise on the way through.
_ENV_KEYS = (
    # AWS / S3-compatible
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_ENDPOINT",
    "AWS_ENDPOINT_URL",
    "AWS_ALLOW_HTTP",
    # Google Cloud Storage
    "GOOGLE_SERVICE_ACCOUNT",
    "GOOGLE_SERVICE_ACCOUNT_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
    # Azure
    "AZURE_STORAGE_ACCOUNT_NAME",
    "AZURE_STORAGE_ACCOUNT_KEY",
    "AZURE_STORAGE_SAS_KEY",
)


def is_object_store(uri: str) -> bool:
    """True if ``uri`` points at a supported cloud object store."""
    scheme = urlparse(uri).scheme.lower()
    return scheme in _OBJECT_STORE_SCHEMES


def resolve_storage_options(
    uri: str,
    explicit: dict[str, str] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str] | None:
    """
    Build the ``storage_options`` dict for a (possibly cloud) ``uri``.

    For a local path this returns ``None`` (LanceDB needs no options). For an
    object-store URI it merges, in increasing precedence:

        1. credentials discovered in the environment (``_ENV_KEYS``);
        2. ``explicit`` options passed by the caller.

    Keys are lowercased to the form object_store expects (``aws_region``, ...).
    An object-store URI with no discoverable options still returns ``{}`` so
    callers can rely on "object store => dict, local => None".
    """
    if not is_object_store(uri):
        return None

    source: Mapping[str, str] = os.environ if env is None else env
    options: dict[str, str] = {}
    for key in _ENV_KEYS:
        value = source.get(key)
        if value:
            options[key.lower()] = value

    if explicit:
        options.update({k.lower(): v for k, v in explicit.items()})

    return options
