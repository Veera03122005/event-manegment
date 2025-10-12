from __future__ import annotations
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd


def build_dynamic_headways_from_predicted_demand(
    predicted_demand_df: pd.DataFrame,
    interval_min: int,
    capacity_default: int = 50,
    target_load_factor: float = 0.7,
    min_headway: float = 4.0,
    max_headway: float = 20.0,
) -> Dict[str, List[float]]:
    # Aggregate demand per route and interval
    # demand_per_interval: passengers per interval
    agg = (
        predicted_demand_df.groupby(['route_id', 'interval_index'])['rate_per_min']
        .sum()
        .reset_index()
    )
    agg['demand_per_interval'] = agg['rate_per_min'] * interval_min

    headways_by_route: Dict[str, List[float]] = {}
    for rid, g in agg.groupby('route_id'):
        headways: List[float] = []
        for _, row in g.sort_values('interval_index').iterrows():
            demand = float(row['demand_per_interval'])
            # vehicles needed in this interval at target load
            vehicles_needed = max(1.0, demand / max(1.0, capacity_default * target_load_factor))
            headway = interval_min / vehicles_needed
            headway = float(np.clip(headway, min_headway, max_headway))
            headways.append(headway)
        headways_by_route[rid] = headways
    return headways_by_route


def feedback_optimize_schedule(
    sim,
    predicted_demand_df: pd.DataFrame,
    capacity_default: int = 50,
    target_load_factor: float = 0.7,
    min_headway: float = 4.0,
    max_headway: float = 20.0,
    until_min: int = 180,
    max_iters: int = 4,
) -> Tuple[Dict[str, List[float]], Dict[str, Any]]:
    # Start from demand-proportional headways
    schedule = build_dynamic_headways_from_predicted_demand(
        predicted_demand_df,
        interval_min=sim.interval_min,
        capacity_default=capacity_default,
        target_load_factor=target_load_factor,
        min_headway=min_headway,
        max_headway=max_headway,
    )

    best_schedule = schedule
    best_results = sim.run(headway_plan_by_route=schedule, predicted_demand_df=predicted_demand_df, until_min=until_min)
    best_score = score_results(best_results)

    for _ in range(max_iters - 1):
        # Adjust headways: if occupancy too high, reduce headway; if too low, increase
        new_schedule: Dict[str, List[float]] = {}
        for rid, arr in best_schedule.items():
            adj = []
            # compute mean occupancy for this route by interval if available
            events = best_results['events']
            if not events.empty:
                events['interval_index'] = (events['time_min'] // sim.interval_min).astype(int)
                route_stats = events[events['route_id'] == rid].groupby('interval_index')['onboard'].mean().to_dict()
            else:
                route_stats = {}

            for i, h in enumerate(arr):
                occ = float(route_stats.get(i, 0.0))
                if occ > capacity_default * target_load_factor * 1.1:
                    h = max(min_headway, h * 0.9)
                elif occ < capacity_default * target_load_factor * 0.7:
                    h = min(max_headway, h * 1.1)
                adj.append(float(h))
            new_schedule[rid] = adj

        results = sim.run(headway_plan_by_route=new_schedule, predicted_demand_df=predicted_demand_df, until_min=until_min)
        s = score_results(results)
        if s < best_score:
            best_score = s
            best_results = results
            best_schedule = new_schedule
        else:
            # no improvement; stop early
            break

    return best_schedule, best_results


def score_results(results: Dict[str, Any]) -> float:
    # Lower is better. Combine wait time and occupancy deviation.
    k = results['kpis']
    wait = float(k.get('wait_mean_min', 10.0) or 10.0)
    occ = float(k.get('avg_occupancy', 0.0) or 0.0)
    # simple heuristic score
    return wait + 0.02 * abs(occ - 35.0)
