"""Local storage envelope shared by sequential trainer campaigns."""
FILE_LIMIT = 16 << 20
RECEIPT_BYTES = 8192
# Four epoch pairs, trainer views, journals, locks, measurement and receipts.
JOB_BYTES = 40 * (FILE_LIMIT + 4096)


def job_grant(epochs):
    block = FILE_LIMIT + 4096
    return JOB_BYTES + (2 + 2 * max(0, epochs - 4)) * block


def validation_reserve(epochs, remaining):
    return remaining * (job_grant(epochs) + RECEIPT_BYTES)


def size(root):
    total = 0
    for path in (root, *root.rglob("*")):
        try:
            record = path.lstat()
        except FileNotFoundError:
            continue  # Atomic replacement or SQLite journal removal during a live sample.
        total += max(record.st_size, record.st_blocks * 512)
    return total
