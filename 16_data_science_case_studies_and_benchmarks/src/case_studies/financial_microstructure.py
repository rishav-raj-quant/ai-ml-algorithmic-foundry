r"""
High-Frequency Market Microstructure: LOB Imbalance, Micro-Price & VPIN (Easley et al., 2012).

Formulations:
- Order Book Imbalance (OBI):
    \text{OBI} = \frac{V_{\text{bid}} - V_{\text{ask}}}{V_{\text{bid}} + V_{\text{ask}}}
- Volume-Synchronized Probability of Toxicity (VPIN):
    \text{VPIN} = \frac{\sum_{\tau=1}^N |V_\tau^B - V_\tau^S|}{N \times V}
"""

from typing import List, Tuple
import numpy as np


class OrderBookMicrostructure:
    """Computes Micro-Price, Queue Imbalance & Order Flow Pressure from Level-2 LOB Snapshots."""

    @staticmethod
    def compute_order_book_imbalance(bid_volumes: np.ndarray, ask_volumes: np.ndarray) -> np.ndarray:
        """
        OBI \in [-1, 1] across multi-level depth.
        """
        total_bid_vol = np.sum(bid_volumes, axis=-1)
        total_ask_vol = np.sum(ask_volumes, axis=-1)
        obi = (total_bid_vol - total_ask_vol) / (total_bid_vol + total_ask_vol + 1e-12)
        return obi

    @staticmethod
    def compute_micro_price(best_bid: np.ndarray, best_ask: np.ndarray, bid_size: np.ndarray, ask_size: np.ndarray) -> np.ndarray:
        """
        Volume-weighted Micro-Price: P_micro = (P_bid * V_ask + P_ask * V_bid) / (V_bid + V_ask).
        """
        num = best_bid * ask_size + best_ask * bid_size
        den = bid_size + ask_size + 1e-12
        return num / den


class VolumeSynchronizedToxicityVPIN:
    """
    Volume-Synchronized Probability of Toxicity (VPIN - Easley, Lopez de Prado, O'Hara 2012).
    Partitions trades into constant volume bars V and measures directional flow toxicity.
    """

    def __init__(self, bar_volume: float = 1000.0, window_bars: int = 50) -> None:
        self.bar_volume = float(bar_volume)
        self.N = int(window_bars)

    def calculate_vpin(self, trade_prices: np.ndarray, trade_volumes: np.ndarray) -> np.ndarray:
        """
        Returns continuous VPIN toxicity time series.
        """
        # Step 1: Bulk volume trade classification via tick rule: sign(Delta P)
        price_diffs = np.diff(np.insert(trade_prices, 0, trade_prices[0]))
        signs = np.sign(price_diffs)
        # Carry forward zero price change sign
        for i in range(1, len(signs)):
            if signs[i] == 0:
                signs[i] = signs[i - 1] if signs[i - 1] != 0 else 1.0

        # Step 2: Bucket trades into constant volume bars of size V
        buy_vols_in_bar = 0.0
        sell_vols_in_bar = 0.0
        current_bar_vol = 0.0
        imbalances = []

        for p, v, s in zip(trade_prices, trade_volumes, signs):
            while v > 0:
                needed = self.bar_volume - current_bar_vol
                if v >= needed:
                    portion = needed
                    v -= needed
                    current_bar_vol = 0.0

                    if s > 0:
                        buy_vols_in_bar += portion
                    else:
                        sell_vols_in_bar += portion

                    # Bar complete: record absolute volume imbalance |V_tau^B - V_tau^S|
                    imbalance = abs(buy_vols_in_bar - sell_vols_in_bar)
                    imbalances.append(imbalance)
                    buy_vols_in_bar = 0.0
                    sell_vols_in_bar = 0.0
                else:
                    if s > 0:
                        buy_vols_in_bar += v
                    else:
                        sell_vols_in_bar += v
                    current_bar_vol += v
                    v = 0.0

        # Step 3: Rolling average over window of N bars
        imbalances = np.array(imbalances)
        if len(imbalances) < self.N:
            return np.array([float(np.mean(imbalances) / self.bar_volume)]) if len(imbalances) > 0 else np.array([0.0])

        vpin = np.convolve(imbalances, np.ones(self.N) / (self.N * self.bar_volume), mode="valid")
        return vpin
