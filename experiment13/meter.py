"""Log board-wide GPU energy during incremental index construction on Windows."""
import ctypes as ct
import time

from experiment13.encode import OUTPUT, run


def main():
    nvml = ct.WinDLL("nvml.dll")
    device = ct.c_void_p()
    reading = ct.c_ulonglong()
    if nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(device)):
        raise RuntimeError("NVML is unavailable. Run experiment13.encode directly.")

    def energy():
        if nvml.nvmlDeviceGetTotalEnergyConsumption(device, ct.byref(reading)):
            raise RuntimeError("GPU energy counter unavailable")
        return reading.value

    OUTPUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    before = energy()
    run()
    after = energy()
    elapsed = time.monotonic() - start
    result = f"{elapsed:.2f},{before},{after},{(after-before)/3600000:.6f}"
    print(result)
    with (OUTPUT / "energy.csv").open("a", encoding="utf-8") as out:
        if out.tell() == 0:
            out.write("wall_seconds,start_mJ,end_mJ,board_Wh\n")
        out.write(result + "\n")
    nvml.nvmlShutdown()


if __name__ == "__main__":
    main()
