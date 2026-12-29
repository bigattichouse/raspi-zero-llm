"""E50d step 3: run scales.c with the physical address of a GPU buffer (uncached), as root."""
import subprocess
from videocore.driver import Driver
with Driver() as drv:
    a = drv.alloc(4 << 20, 'uint32')
    print(subprocess.run(['./scales', hex(a.address)], capture_output=True, text=True).stdout, end='')
