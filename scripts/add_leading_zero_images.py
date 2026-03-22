from pathlib import Path
import re

for folder in ["rgb", "depth"]:
    for p in Path(folder).iterdir():
        m = re.search(r'_(\d{4})(?=\D)', p.name)
        if m:
            new_name = re.sub(r'_(\d{4})(?=\D)', r'_0\1', p.name)
            p.rename(p.with_name(new_name))
