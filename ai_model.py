from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import joblib

try:
    from xgboost import XGBRegressor  # optional
    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False


def _time_features(minute_of_day: int) -> Dict[str, float]:
    # Encode cyclical time-of-day
    rad = 2 * math.pi * (minute_of_day / 1440.0)
    return {
        'tod_sin': math.sin(rad),
        'tod_cos': math.cos(rad),
    }


def generate_synthetic_demand(
    network_json_path: str,
    out_csv_path: str,
    days: int = 14,
    interval_min: int = 15,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    with open(network_json_path, 'r') as f:
        network = json.load(f)
    routes = [r['id'] for r in network['routes']]

    # Each stop produces demand for downstream along the same route.
    stops_by_route = {r['id']: r['stops'] for r in network['routes']}

    rows = []
    minutes_per_day = 24 * 60
    intervals_per_day = minutes_per_day // interval_min

    for day in range(days):
        dow = day % 7
        weekday_multiplier = 1.0 if dow in (5, 6) else 1.2  # weekends lower demand
        for interval_index in range(intervals_per_day):
            minute_of_day = interval_index * interval_min
            base_level = 6.0  # baseline per stop per interval
            # Rush hour bumps
            is_morning_peak = 7 * 60 <= minute_of_day < 9 * 60
            is_evening_peak = 16 * 60 <= minute_of_day < 19 * 60
            peak_multiplier = 2.5 if (is_morning_peak or is_evening_peak) else 1.0

            for rid in routes:
                stops = stops_by_route[rid]
                for origin_idx, origin_stop in enumerate(stops[:-1]):
                    # downstream stops exist
                    mean_count = base_level * weekday_multiplier * peak_multiplier
                    # random fluctuation
                    lam = max(0.1, mean_count + rng.normal(0, 1.5))
                    count = max(0, int(rng.poisson(lam)))
                    rows.append({
                        'day': day,
                        'dow': dow,
                        'interval_index': interval_index,
                        'minute_of_day': minute_of_day,
                        'route_id': rid,
                        'origin_stop': origin_stop,
                        'count': count,
                    })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv_path, index=False)


def _prepare_training_frame(demand_csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(demand_csv_path)
    df['tod_sin'] = df['minute_of_day'].apply(lambda m: math.sin(2 * math.pi * (m / 1440.0)))
    df['tod_cos'] = df['minute_of_day'].apply(lambda m: math.cos(2 * math.pi * (m / 1440.0)))
    return df


def train_demand_model(
    demand_csv_path: str,
    model_type: str = 'rf',
    model_out_path: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    df = _prepare_training_frame(demand_csv_path)

    features = ['tod_sin', 'tod_cos', 'dow']
    # One-hot route and stop
    df['key_route'] = df['route_id']
    df['key_stop'] = df['origin_stop']
    cat = df[['key_route', 'key_stop']]
    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    ohe_mat = ohe.fit_transform(cat)
    X_num = df[features].values
    X = np.concatenate([X_num, ohe_mat], axis=1)
    y = df['count'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    if model_type == 'xgb' and HAS_XGB:
        model = XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective='reg:squarederror',
            random_state=random_state,
            n_jobs=4,
        )
    else:
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))

    artifact = {
        'model_type': model_type if (model_type != 'xgb' or HAS_XGB) else 'rf',
        'ohe_categories': ohe.categories_,
        'ohe': ohe,
        'model': model,
        'features': features,
    }

    if model_out_path:
        joblib.dump(artifact, model_out_path)

    return {'mae': mae, 'model_type': artifact['model_type']}


def load_trained_model(path: str) -> Dict[str, Any]:
    return joblib.load(path)


def predict_demand_for_horizon(
    model: Optional[Dict[str, Any]],
    network_json_path: str,
    horizon_minutes: int = 180,
    interval_min: int = 15,
    scenario: str = 'base',
    seed: int = 42,
) -> pd.DataFrame:
    with open(network_json_path, 'r') as f:
        network = json.load(f)

    rng = np.random.default_rng(seed)
    routes = [r['id'] for r in network['routes']]
    stops_by_route = {r['id']: r['stops'] for r in network['routes']}

    intervals = math.ceil(horizon_minutes / interval_min)
    rows = []

    def scenario_multiplier(minute_of_day: int, rid: str, stop: str) -> float:
        # Simple scenario knobs
        if scenario == 'rush_hour':
            if (7 * 60 <= minute_of_day < 9 * 60) or (16 * 60 <= minute_of_day < 19 * 60):
                return 2.2
            return 1.0
        if scenario == 'event':
            # Event around minute 90 near central stop S5
            if 75 <= minute_of_day <= 120 and stop == 'S5':
                return 3.0
            return 1.0
        return 1.0

    for interval_index in range(intervals):
        minute_of_day = interval_index * interval_min
        for rid in routes:
            stops = stops_by_route[rid]
            downstream_stops = stops[:-1]  # last stop cannot originate
            for origin_stop in downstream_stops:
                mult = scenario_multiplier(minute_of_day, rid, origin_stop)
                if model is None:
                    # base: reuse the same synthetic logic as generator
                    base_level = 6.0
                    is_morning_peak = 7 * 60 <= minute_of_day < 9 * 60
                    is_evening_peak = 16 * 60 <= minute_of_day < 19 * 60
                    peak_multiplier = 2.5 if (is_morning_peak or is_evening_peak) else 1.0
                    lam = max(0.1, base_level * peak_multiplier * mult)
                    count = max(0, int(rng.poisson(lam)))
                else:
                    # Build features row for the OHE and numerical feats
                    tod_sin = math.sin(2 * math.pi * (minute_of_day / 1440.0))
                    tod_cos = math.cos(2 * math.pi * (minute_of_day / 1440.0))
                    dow = 2  # assume weekday
                    X_num = np.array([[tod_sin, tod_cos, dow]])
                    ohe: Any = model['ohe']
                    cat = ohe.transform([[rid, origin_stop]])
                    X = np.concatenate([X_num, cat], axis=1)
                    pred = float(model['model'].predict(X)[0])
                    count = max(0.0, pred * mult)
                rate_per_min = float(count) / float(interval_min)
                rows.append({
                    'interval_index': interval_index,
                    'minute_of_day': minute_of_day,
                    'route_id': rid,
                    'origin_stop': origin_stop,
                    'rate_per_min': rate_per_min,
                })

    return pd.DataFrame(rows)
