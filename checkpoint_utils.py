import os
import time
from pathlib import Path


def replace_with_retry(source, destination, retries=5, initial_delay=0.1):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    delay = initial_delay
    for attempt in range(retries + 1):
        try:
            os.replace(source, destination)
            return
        except PermissionError as error:
            if attempt == retries:
                raise PermissionError(
                    f"Could not replace checkpoint {destination} after "
                    f"{retries + 1} attempts; another process may be holding "
                    "the file open."
                ) from error
            time.sleep(delay)
            delay *= 2
