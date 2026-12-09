import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

NUM_LAYERS = 16
HIDDEN_DIM = 2048
BYTES_PER_ELEM = 4  # torch.float32
RETURN_TOKEN_BYTES = 8  # int64 first_token_id


class PartitionSelector:
    """
    TTFT-Aware Online Partition-Selection Engine for Split LLM Prefill.
    Uses precomputed prefix/suffix layer latency sums to select
    k* = argmin_{k in K} TTFT_hat(n, k, B) in O(L) time and O(L) space.
    """

    def __init__(
        self,
        summary_path: str = os.path.join("milestone1_results", "modeling_summary.json"),
        profile_csv_path: str = os.path.join("milestone1_results", "task4b_per_layer_profile.csv"),
        model_type: str = "Linear_PerLayer",
    ):
        with open(summary_path, "r", encoding="utf-8") as f:
            self.summary = json.load(f)

        self.model_type = model_type
        self.num_layers = NUM_LAYERS
        self.t_other_coeffs = self.summary["t_other_linear_coeffs_ms"]

        # Average-layer polynomial coefficients
        self.loc_lin_avg = np.array(self.summary["linear_avg_layer_coeffs_ms"]["local_slope_intercept"])
        self.edg_lin_avg = np.array(self.summary["linear_avg_layer_coeffs_ms"]["edge_slope_intercept"])
        self.loc_quad_avg = np.array(self.summary["quadratic_avg_layer_coeffs_ms"]["local_a_b_c"])
        self.edg_quad_avg = np.array(self.summary["quadratic_avg_layer_coeffs_ms"]["edge_a_b_c"])

        # Fit per-layer polynomials from Task 4.B training turns if available
        self.loc_per_layer = {}
        self.edg_per_layer = {}
        deg = 2 if "Quadratic" in model_type else 1
        if os.path.exists(profile_csv_path):
            df_4b = pd.read_csv(profile_csv_path)
            train = df_4b[~df_4b["is_held_out"]]
            for l_idx in range(1, self.num_layers + 1):
                sub_l = train[(train["instance"] == "local") & (train["layer"] == l_idx)]
                sub_e = train[(train["instance"] == "edge") & (train["layer"] == l_idx)]
                self.loc_per_layer[l_idx] = np.polyfit(sub_l["input_tokens"].values, sub_l["layer_ms"].values, deg=deg)
                self.edg_per_layer[l_idx] = np.polyfit(sub_e["input_tokens"].values, sub_e["layer_ms"].values, deg=deg)
        else:
            fallback_l = self.loc_quad_avg if deg == 2 else self.loc_lin_avg
            fallback_e = self.edg_quad_avg if deg == 2 else self.edg_lin_avg
            for l_idx in range(1, self.num_layers + 1):
                self.loc_per_layer[l_idx] = fallback_l
                self.edg_per_layer[l_idx] = fallback_e

    def _layer_vectors(self, n: float) -> Tuple[List[float], List[float]]:
        """Evaluates per-layer latency vectors t_local[0..L-1] and t_edge[0..L-1] for context length n."""
        if "AvgLayer" in self.model_type:
            c_loc = self.loc_quad_avg if "Quadratic" in self.model_type else self.loc_lin_avg
            c_edg = self.edg_quad_avg if "Quadratic" in self.model_type else self.edg_lin_avg
            v_loc = float(np.polyval(c_loc, n))
            v_edg = float(np.polyval(c_edg, n))
            return [v_loc] * self.num_layers, [v_edg] * self.num_layers

        t_loc = [float(np.polyval(self.loc_per_layer[l], n)) for l in range(1, self.num_layers + 1)]
        t_edg = [float(np.polyval(self.edg_per_layer[l], n)) for l in range(1, self.num_layers + 1)]
        return t_loc, t_edg

    def _predict_t_other(self, n: float, k: int) -> float:
        if k == 0:
            c = self.t_other_coeffs["full_edge"]
        elif k == self.num_layers:
            c = self.t_other_coeffs["full_local"]
        else:
            c = self.t_other_coeffs["intermediate"]
        return float(c[0] * n + c[1])

    def _predict_t_comm(self, n: float, k: int, bandwidth_mbps: float, prompt_bytes: Optional[int] = None) -> float:
        if k == self.num_layers:
            return 0.0
        if k == 0:
            # Raw UTF-8 prompt bytes (~4.2 bytes/token) + 8-byte return token ID
            s_fwd = prompt_bytes if prompt_bytes is not None else int(round(4.2 * n))
            s_total = s_fwd + RETURN_TOKEN_BYTES
        else:
            # Intermediate float32 activation tensor [1, n, 2048] + 8-byte return token ID
            s_total = (int(n) * HIDDEN_DIM * BYTES_PER_ELEM) + RETURN_TOKEN_BYTES
        bw_bytes_per_sec = (bandwidth_mbps * 1_000_000.0) / 8.0
        return (s_total / bw_bytes_per_sec) * 1000.0

    def predict_ttft(self, n: float, k: int, bandwidth_mbps: float, prompt_bytes: Optional[int] = None) -> float:
        t_loc, t_edg = self._layer_vectors(n)
        t_comp = sum(t_loc[:k]) + sum(t_edg[k:])
        t_comm = self._predict_t_comm(n, k, bandwidth_mbps, prompt_bytes)
        t_oth = self._predict_t_other(n, k)
        return t_comp + t_comm + t_oth

    def select_optimal_split(
        self,
        n: float,
        bandwidth_mbps: float,
        candidate_ks: Optional[List[int]] = None,
        prompt_bytes: Optional[int] = None,
    ) -> Tuple[int, float, Dict[int, float]]:
        """
        Exact O(L) Prefix-Sum / Suffix-Sum Partition-Selection Algorithm.
        Returns (best_k, min_predicted_ttft_ms, all_candidate_predictions).
        """
        L = self.num_layers
        if candidate_ks is None:
            candidate_ks = list(range(L + 1))

        t_loc, t_edg = self._layer_vectors(n)

        # 1. Precompute prefix sums P_loc[k] = sum_{l=1..k} t_loc[l-1] in O(L)
        prefix_loc = [0.0] * (L + 1)
        for i in range(1, L + 1):
            prefix_loc[i] = prefix_loc[i - 1] + t_loc[i - 1]

        # 2. Precompute suffix sums S_edg[k] = sum_{l=k+1..L} t_edg[l-1] in O(L)
        suffix_edg = [0.0] * (L + 1)
        for i in range(L - 1, -1, -1):
            suffix_edg[i] = suffix_edg[i + 1] + t_edg[i]

        # 3. Single pass over candidate splits k in O(|K|) = O(L)
        best_k = candidate_ks[0]
        best_ttft = float("inf")
        predictions: Dict[int, float] = {}

        for k in candidate_ks:
            t_comp = prefix_loc[k] + suffix_edg[k]
            t_comm = self._predict_t_comm(n, k, bandwidth_mbps, prompt_bytes)
            t_oth = self._predict_t_other(n, k)
            total_ms = t_comp + t_comm + t_oth
            predictions[k] = total_ms
            if total_ms < best_ttft:
                best_ttft = total_ms
                best_k = k

        return best_k, best_ttft, predictions

    @staticmethod
    def benchmark_scaling_synthetic(num_layers: int, candidate_ks: List[int], use_prefix_sum: bool = True) -> int:
        """
        Pure algorithmic kernel for verifying O(M) vs O(M^2) runtime scaling
        across arbitrary layer counts L and candidate counts M = len(candidate_ks).
        """
        t_loc = [0.53 * 256 + 13.3] * num_layers
        t_edg = [0.19 * 256 + 13.4] * num_layers
        best_k = candidate_ks[0]
        best_val = float("inf")

        if use_prefix_sum:
            prefix_loc = [0.0] * (num_layers + 1)
            for i in range(1, num_layers + 1):
                prefix_loc[i] = prefix_loc[i - 1] + t_loc[i - 1]
            suffix_edg = [0.0] * (num_layers + 1)
            for i in range(num_layers - 1, -1, -1):
                suffix_edg[i] = suffix_edg[i + 1] + t_edg[i]

            for k in candidate_ks:
                comm = 0.0 if k == num_layers else (16.0 if k == 0 else 1677.7)
                val = prefix_loc[k] + suffix_edg[k] + comm + 90.0
                if val < best_val:
                    best_val = val
                    best_k = k
        else:
            for k in candidate_ks:
                comp = 0.0
                for i in range(k):
                    comp += t_loc[i]
                for i in range(k, num_layers):
                    comp += t_edg[i]
                comm = 0.0 if k == num_layers else (16.0 if k == 0 else 1677.7)
                val = comp + comm + 90.0
                if val < best_val:
                    best_val = val
                    best_k = k
        return best_k