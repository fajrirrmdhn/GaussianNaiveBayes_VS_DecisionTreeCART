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

class DecisionNode:
    __slots__ = ("feature_index", "threshold", "left", "right", "value")

    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

class CARTBruteForceClassifier:
    def __init__(self, max_depth=4, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    @staticmethod
    def gini_from_counts(counts, total):
        if total == 0:
            return 0.0
        impurity = 1.0
        for count in counts.values():
            probability = count / total
            impurity -= probability * probability
        return impurity

    @staticmethod
    def majority_class(y):
        return Counter(y).most_common(1)[0][0]

    def find_best_split(self, X, y):
        n_samples = len(y)
        n_features = len(X[0])
        best_gini = float("inf")
        best_feature = None
        best_threshold = None

        for feature_index in range(n_features):
            feature_column = [row[feature_index] for row in X]

            for threshold in set(feature_column):
                left_counts = {}
                right_counts = {}
                n_left = 0
                n_right = 0

                for i, label in enumerate(y):
                    if feature_column[i] <= threshold:
                        left_counts[label] = left_counts.get(label, 0) + 1
                        n_left += 1
                    else:
                        right_counts[label] = right_counts.get(label, 0) + 1
                        n_right += 1

                if n_left == 0 or n_right == 0:
                    continue

                gini_left = self.gini_from_counts(left_counts, n_left)
                gini_right = self.gini_from_counts(right_counts, n_right)
                weighted_gini = (
                    n_left / n_samples * gini_left
                    + n_right / n_samples * gini_right
                )

                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature_index
                    best_threshold = threshold

        return best_feature, best_threshold

    def build_tree(self, X, y, depth=0):
        n_samples = len(y)

        if (
            len(set(y)) == 1
            or depth >= self.max_depth
            or n_samples < self.min_samples_split
        ):
            return DecisionNode(value=self.majority_class(y))

        feature_index, threshold = self.find_best_split(X, y)
        if feature_index is None:
            return DecisionNode(value=self.majority_class(y))

        X_left, y_left = [], []
        X_right, y_right = [], []

        for x, label in zip(X, y):
            if x[feature_index] <= threshold:
                X_left.append(x)
                y_left.append(label)
            else:
                X_right.append(x)
                y_right.append(label)

        if not y_left or not y_right:
            return DecisionNode(value=self.majority_class(y))

        left = self.build_tree(X_left, y_left, depth + 1)
        right = self.build_tree(X_right, y_right, depth + 1)
        return DecisionNode(feature_index, threshold, left, right)

    def fit(self, X, y):
        self.root = self.build_tree(X, y)
        return self

    def predict_one(self, x):
        node = self.root
        while node.value is None:
            node = node.left if x[node.feature_index] <= node.threshold else node.right
        return node.value

    def predict(self, X):
        return [self.predict_one(x) for x in X]

    def load_dataset(csv_path):
        dataframe = pd.read_csv(csv_path).dropna()
        if "Class" not in dataframe.columns:
            raise ValueError("Kolom target 'Class' tidak ditemukan dalam CSV.")
    
        feature_names = list(
            dataframe.drop(columns=["Class"])
            .select_dtypes(include=[np.number])
            .columns
        )
        X = dataframe[feature_names].values
        y = LabelEncoder().fit_transform(dataframe["Class"].values)
    
        print("Dataset dimuat : CSV")
        print(f"Total sampel   : {X.shape[0]}")
        print(f"Jumlah fitur m : {X.shape[1]} ({feature_names[0]} s.d. {feature_names[-1]})")
        print(f"Jumlah kelas C : {len(np.unique(y))}\n")
        return X, y, feature_names
    
    
    def accuracy_score(y_true, y_pred):
        correct = sum(actual == predicted for actual, predicted in zip(y_true, y_pred))
        return correct / len(y_true) * 100.0
    
    
    def benchmark_model(model_factory, X_train, y_train, X_test, y_test):
        times = []
        trained_model = None
    
        for _ in range(N_REPEATS):
            gc.collect()
            model = model_factory()
            start = time.perf_counter()
            model.fit(X_train, y_train)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
            trained_model = model
    
        gc.collect()
        tracemalloc.start()
        memory_model = model_factory()
        memory_model.fit(X_train, y_train)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    
        prediction = trained_model.predict(X_test)
        acc = accuracy_score(y_test, prediction)
    
        return (
            float(np.min(times)),
            float(np.mean(times)),
            float(np.std(times)),
            peak_bytes / 1024.0,
            acc,
        )
    
    
    def compute_doubling_table(results):
        rows = []
        for data_type, group in results.groupby("data_type", sort=False):
            group = group.sort_values("n_samples").reset_index(drop=True)
            for i in range(1, len(group)):
                previous = group.iloc[i - 1]
                current = group.iloc[i]
                rows.append({
                    "jenis_data": data_type,
                    "transisi_n": f"{int(previous.n_samples)} -> {int(current.n_samples)}",
                    "n_lama": int(previous.n_samples),
                    "n_baru": int(current.n_samples),
                    "gnb_rasio_ganda": round(
                        current.gnb_min_time_sec / previous.gnb_min_time_sec, 3
                    ),
                    "gnb_target_teori": "2.000 (O(n))",
                    "cart_rasio_ganda": round(
                        current.cart_min_time_sec / previous.cart_min_time_sec, 3
                    ),
                    "cart_target_teori": "4.000 (O(n^2))",
                })
        return pd.DataFrame(rows)
    
    
    def compute_constant_ratio_table(results):
        rows = []
        for _, row in results.iterrows():
            n = int(row.n_samples)
            gnb_time = row.gnb_min_time_sec
            cart_time = row.cart_min_time_sec
            rows.append({
                "jenis_data": row.data_type,
                "n_samples": n,
                "gnb_T_per_n_us": gnb_time / n * 1e6,
                "gnb_T_per_nlogn_us": gnb_time / (n * math.log2(n)) * 1e6,
                "cart_T_per_n_ms": cart_time / n * 1e3,
                "cart_T_per_nlogn_ms": cart_time / (n * math.log2(n)) * 1e3,
                "cart_T_per_n2_us": cart_time / (n ** 2) * 1e6,
            })
        return pd.DataFrame(rows)
    
    
    def r2_curve_fit(x, y, degree):
        coefficients = np.polyfit(x, y, degree)
        prediction = np.polyval(coefficients, x)
        residual = np.sum((y - prediction) ** 2)
        total = np.sum((y - np.mean(y)) ** 2)
        r2 = 1.0 - residual / total if total > 0 else 1.0
        return r2, prediction
