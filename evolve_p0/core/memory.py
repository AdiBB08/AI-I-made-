"""RAM-/VRAM-Messung und feste Obergrenzen."""
import psutil
import torch

GB = 1024 ** 3


class MemoryBudget:
    def __init__(self, ram_gb=8.0, vram_gb=4.0, device="cpu"):
        self.ram_limit = ram_gb * GB
        self.vram_limit = vram_gb * GB
        self.device = torch.device("cuda:0" if device == "cuda" else device)
        self.peak_ram = 0
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            # Harte Grenze für den PyTorch-Speicherverwalter dieses Prozesses
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, self.vram_limit / total), self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

    def check(self):
        """Misst den Verbrauch und bricht bei Überschreitung ab."""
        ram = psutil.Process().memory_info().rss
        self.peak_ram = max(self.peak_ram, ram)
        if ram > self.ram_limit:
            raise MemoryError(f"RAM-Budget überschritten: {ram / GB:.2f} GB")
        if self.peak_vram() > self.vram_limit:
            raise MemoryError("VRAM-Budget überschritten")

    def peak_vram(self):
        if self.device.type != "cuda":
            return 0
        return torch.cuda.max_memory_reserved(self.device)
