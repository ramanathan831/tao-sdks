"""I/O wrapper for containerized jobs.

Builds a shell command that:
1. Inlines a minimal I/O helper script
2. Downloads inputs from S3
3. Runs the agent's command AS-IS (no quoting/nesting issues)
4. Uploads outputs to S3
"""

from __future__ import annotations

import json

# Minimal I/O helper inlined into containers via heredoc.
# Handles S3 download/upload using fsspec.
_IO_HELPER = '''
import json, os, sys, logging, shutil
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("io_helper")

try:
    import fsspec
except ImportError:
    os.system("pip install fsspec s3fs 2>/dev/null")
    import fsspec

def get_fs():
    opts = {}
    ak = os.environ.get("AWS_ACCESS_KEY_ID", "")
    sk = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
    ep = os.environ.get("AWS_ENDPOINT_URL", "")
    if ak: opts["key"] = ak
    if sk: opts["secret"] = sk
    if ep: opts["client_kwargs"] = {"endpoint_url": ep}
    return fsspec.filesystem("s3", **opts)

def download(inputs_json, mount_path=None):
    inputs = json.loads(inputs_json)
    fs = get_fs()
    for container_path, s3_uri in inputs.items():
        if not s3_uri or "://" not in s3_uri:
            continue
        if mount_path:
            local = os.path.join(mount_path, s3_uri.split("://", 1)[1])
        else:
            local = container_path
        if os.path.exists(local):
            logger.info("Already exists: %s", local)
        else:
            os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
            key = s3_uri.split("://", 1)[1].rstrip("/")
            if fs.isdir(key):
                logger.info("Downloading folder: %s -> %s", s3_uri, local)
                for f in fs.find(key):
                    if fs.isdir(f): continue
                    rel = f[len(key):].lstrip("/")
                    dst = os.path.join(local, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with fsspec.open(f"s3://{f}", "rb") as src, open(dst, "wb") as d:
                        shutil.copyfileobj(src, d)
            else:
                logger.info("Downloading file: %s -> %s", s3_uri, local)
                with fsspec.open(s3_uri, "rb") as src, open(local, "wb") as d:
                    shutil.copyfileobj(src, d)

def upload(outputs_json, results_dir):
    outputs = json.loads(outputs_json)
    if not results_dir:
        return
    fs = get_fs()
    for container_path in outputs:
        if not os.path.exists(container_path):
            logger.warning("Output not found: %s", container_path)
            continue
        remote = results_dir.rstrip("/")
        if os.path.isdir(container_path):
            for root, dirs, files in os.walk(container_path):
                for f in files:
                    local_f = os.path.join(root, f)
                    rel = os.path.relpath(local_f, container_path)
                    with open(local_f, "rb") as src, fsspec.open(f"{remote}/{rel}", "wb") as dst:
                        shutil.copyfileobj(src, dst)
            logger.info("Uploaded folder: %s -> %s", container_path, remote)
        else:
            fname = os.path.basename(container_path)
            with open(container_path, "rb") as src, fsspec.open(f"{remote}/{fname}", "wb") as dst:
                shutil.copyfileobj(src, dst)
            logger.info("Uploaded file: %s -> %s", container_path, remote)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "download":
        download(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif mode == "upload":
        upload(sys.argv[2], sys.argv[3])
'''


def wrap_command_with_io(
    command: str,
    inputs: dict | None,
    outputs: list | None,
    results_dir: str,
    job_id: str,
    mount_path: str | None = None,
) -> str:
    """Wrap an agent's command with S3 I/O: download → run → upload.

    The agent's command runs AS-IS in the shell — no quoting, no nesting
    inside another script's CLI args. Heredocs, quotes, anything works.

    Returns a shell script string that:
    1. Inlines a minimal I/O helper
    2. Downloads inputs from S3
    3. Runs the agent's command directly
    4. Uploads outputs to S3
    """
    if not inputs and not outputs:
        return command

    inputs_json = json.dumps(inputs or {})
    outputs_json = json.dumps(outputs or [])
    mount_arg = f" '{mount_path}'" if mount_path else ""

    parts = [
        # 1. Inline the I/O helper
        f"cat > /tmp/io_helper.py << 'IO_EOF'\n{_IO_HELPER}IO_EOF",
        # 2. Download inputs from S3
        f"python /tmp/io_helper.py download '{inputs_json}'{mount_arg}",
        # 3. Run agent's command AS-IS
        command,
        # 4. Upload outputs to S3
        f"python /tmp/io_helper.py upload '{outputs_json}' '{results_dir}'",
    ]
    return "\n".join(parts)
