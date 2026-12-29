from pathlib import Path
import gzip

for path in sorted(Path(__file__).parent.glob("*.gz")):
    with gzip.open(path, "rt", errors="replace") as log:
        for line in log:
            if line.startswith(("T ", "BT ", "DONE ", "BDONE ", "TRACE209 ", "INFO ")) or "error:" in line:
                print(path.name, line.rstrip())
