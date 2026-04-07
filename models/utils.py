import os, sys

def _init_worker_logging(log_path: str):
    # Apri in append, line-buffered (più immediato)
    f = open(log_path, "a", encoding="utf-8", buffering=1)

    # Reindirizza sys.*
    sys.stdout = f
    sys.stderr = f

    # Reindirizza anche i file descriptor (più robusto con librerie/C extensions)
    os.dup2(f.fileno(), 1)  # stdout
    os.dup2(f.fileno(), 2)  # stderr

    # (opzionale) forza flush frequente
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass