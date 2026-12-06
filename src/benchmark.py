import gc
import math
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder


RANDOM_SEED = 42
SAMPLE_SIZES = [100, 200, 400, 800, 1600]
TEST_SIZE = 500
MAX_DEPTH_CART = 4
N_REPEATS = 5


def get_and_save_machine_specs(output_dir, random_seed=RANDOM_SEED):
    cpu_name = platform.processor() or "Tidak terdeteksi"

    if platform.system() == "Linux" and os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as cpu_file:
                for line in cpu_file:
                    if "model name" in line:
                        cpu_name = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass
    elif platform.system() == "Windows":
        try:
            output = subprocess.check_output("wmic cpu get name", shell=True).decode()
            values = [line.strip() for line in output.splitlines() if line.strip() and "Name" not in line]
            if values:
                cpu_name = values[0]
        except Exception:
            pass

    ram_gb = "Tidak terdeteksi"
    try:
        if hasattr(os, "sysconf"):
            names = os.sysconf_names
            if "SC_PAGE_SIZE" in names and "SC_PHYS_PAGES" in names:
                ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                ram_gb = f"{ram_bytes / (1024 ** 3):.2f} GB"
        elif platform.system() == "Windows":
            output = subprocess.check_output(
                "wmic ComputerSystem get TotalPhysicalMemory",
                shell=True,
            ).decode()
            values = [line.strip() for line in output.splitlines() if line.strip().isdigit()]
            if values:
                ram_gb = f"{int(values[0]) / (1024 ** 3):.2f} GB"
    except Exception:
        pass

    specs = {
        "Sistem Operasi": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "Prosesor (CPU)": cpu_name,
        "Jumlah Core Logis": str(os.cpu_count()),
        "Kapasitas RAM": ram_gb,
        "Bahasa & Versi": f"Python {sys.version.split()[0]}",
        "Versi Library": (
            f"NumPy {np.__version__}, Pandas {pd.__version__}, "
            f"Scikit-learn {sklearn.__version__}"
        ),
        "Random Seed": str(random_seed),
    }

    text = ["=== SPESIFIKASI MESIN & KONFIGURASI EKSPERIMEN ==="]
    text.extend(f"{key:<20}: {value}" for key, value in specs.items())

    print("\n".join(text) + "\n")
    (output_dir / "spesifikasi_mesin_dan_konfigurasi.txt").write_text(
        "\n".join(text) + "\n",
        encoding="utf-8",
    )

class IncrementalGaussianNB:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.n_features = 0
        self.total_samples = 0
        self.class_counts = {}
        self.means = {}
        self.m2 = {}
        self.priors = {}
        self.variances = {}

    def partial_fit_one(self, x, y):
        if self.n_features == 0:
            self.n_features = len(x)

        if y not in self.class_counts:
            self.class_counts[y] = 0
            self.means[y] = [0.0] * self.n_features
            self.m2[y] = [0.0] * self.n_features

        self.total_samples += 1
        self.class_counts[y] += 1
        k = self.class_counts[y]

        for j, val in enumerate(x):
            mean = self.means[y][j]
            delta = val - mean
            mean += delta / k
            delta2 = val - mean
            self.means[y][j] = mean
            self.m2[y][j] += delta * delta2

    def fit(self, X, y):
        self.n_features = len(X[0])
        self.total_samples = 0
        self.class_counts = {}
        self.means = {}
        self.m2 = {}

        for x, label in zip(X, y):
            self.partial_fit_one(x, label)

        self.priors = {}
        self.variances = {}
        for label, count in self.class_counts.items():
            self.priors[label] = count / self.total_samples
            self.variances[label] = [
                (m2_value / count) + self.var_smoothing
                for m2_value in self.m2[label]
            ]
        return self

    def predict_one(self, x):
        best_class = None
        best_log_prob = -float("inf")

        for label in self.class_counts:
            log_prob = math.log(self.priors[label])
            for j, value in enumerate(x):
                variance = self.variances[label][j]
                diff = value - self.means[label][j]
                log_prob += -0.5 * math.log(2.0 * math.pi * variance)
                log_prob -= diff * diff / (2.0 * variance)

            if log_prob > best_log_prob:
                best_log_prob = log_prob
                best_class = label
        return best_class

    def predict(self, X):
        return [self.predict_one(x) for x in X]
