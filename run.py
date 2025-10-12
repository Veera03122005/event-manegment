#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

from simulation import TransportSimulation, load_network
from ai_model import (
    generate_synthetic_demand,
    train_demand_model,
    load_trained_model,
    predict_demand_for_horizon,
)
from optimization import (
    build_dynamic_headways_from_predicted_demand,
    feedback_optimize_schedule,
)

DATA_DIR = Path('data/synthetic')
MODELS_DIR = Path('models/saved')
OUTPUTS_DIR = Path('outputs/simulations')


def ensure_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def cmd_generate_data(args):
    ensure_dirs()
    network_path = DATA_DIR / 'network.json'
    demand_path = DATA_DIR / 'demand.csv'

    if not network_path.exists():
        print('Creating synthetic network at', network_path)
        create_synthetic_network(network_path)
    else:
        print('Synthetic network already exists at', network_path)

    print('Generating synthetic demand at', demand_path)
    generate_synthetic_demand(
        network_json_path=str(network_path),
        out_csv_path=str(demand_path),
        days=args.days,
        interval_min=args.interval,
        seed=args.seed,
    )
    print('Done.')


def create_synthetic_network(out_path: Path):
    # Simple 3x3 grid of stops with two routes crossing in the middle
    stops = []
    stop_ids = []
    idx = 1
    positions = {}
    for y in range(3):
        for x in range(3):
            sid = f"S{idx}"
            stop_ids.append(sid)
            stops.append({
                'id': sid,
                'name': f'Stop {idx}',
                'x': float(x),
                'y': float(y),
            })
            positions[sid] = (x, y)
            idx += 1

    # Route R1: horizontal middle row (S4 -> S5 -> S6)
    route_r1 = ['S4', 'S5', 'S6', 'S5', 'S4']  # bidirectional loop simplified
    # Route R2: vertical middle column (S2 -> S5 -> S8)
    route_r2 = ['S2', 'S5', 'S8', 'S5', 'S2']

    routes = [
        {
            'id': 'R1',
            'name': 'Crosstown East-West',
            'stops': route_r1,
            'speed_kmph': 28.0,
            'vehicle_capacity': 50,
        },
        {
            'id': 'R2',
            'name': 'Uptown-Downtown',
            'stops': route_r2,
            'speed_kmph': 26.0,
            'vehicle_capacity': 50,
        },
    ]

    network = {
        'stops': stops,
        'routes': routes,
        # Optional explicit edges (derived if omitted)
        'edges': []
    }

    with open(out_path, 'w') as f:
        json.dump(network, f, indent=2)


def cmd_train(args):
    ensure_dirs()
    demand_csv = DATA_DIR / 'demand.csv'
    if not demand_csv.exists():
        raise SystemExit('Demand CSV not found. Run generate-data first.')

    model_path = MODELS_DIR / 'demand_model.pkl'
    metrics = train_demand_model(
        demand_csv_path=str(demand_csv),
        model_type=args.model,
        model_out_path=str(model_path),
        test_size=0.2,
        random_state=args.seed,
    )
    print('Training complete. Metrics:')
    for k, v in metrics.items():
        print(f"  {k}: {v}")


def cmd_simulate(args):
    ensure_dirs()
    network = load_network(str(DATA_DIR / 'network.json'))

    # Load model if present; otherwise use synthetic demand directly
    model = None
    model_path = MODELS_DIR / 'demand_model.pkl'
    if model_path.exists():
        model = load_trained_model(str(model_path))
        print('Loaded trained demand model.')
    else:
        print('No trained model found; using base synthetic demand patterns.')

    predicted = predict_demand_for_horizon(
        model=model,
        network_json_path=str(DATA_DIR / 'network.json'),
        horizon_minutes=args.minutes,
        interval_min=args.interval,
        scenario=args.scenario,
        seed=args.seed,
    )

    # Build a simple dynamic headway plan from predicted demand
    schedule = build_dynamic_headways_from_predicted_demand(
        predicted_demand_df=predicted,
        interval_min=args.interval,
        capacity_default=50,
        target_load_factor=args.target_load,
        min_headway=args.min_headway,
        max_headway=args.max_headway,
    )

    sim = TransportSimulation(
        network=network,
        interval_min=args.interval,
        random_seed=args.seed,
    )

    results = sim.run(
        headway_plan_by_route=schedule,
        predicted_demand_df=predicted,
        until_min=args.minutes,
    )

    out_dir = OUTPUTS_DIR / 'latest'
    out_dir.mkdir(parents=True, exist_ok=True)
    results['events'].to_csv(out_dir / 'events.csv', index=False)
    results['passengers'].to_csv(out_dir / 'passengers.csv', index=False)

    kpis = results['kpis']
    print('Simulation KPIs:')
    for k, v in kpis.items():
        print(f"  {k}: {v}")


def cmd_optimize(args):
    ensure_dirs()
    network = load_network(str(DATA_DIR / 'network.json'))

    # Load model if present; otherwise use base patterns
    model = None
    model_path = MODELS_DIR / 'demand_model.pkl'
    if model_path.exists():
        model = load_trained_model(str(model_path))
        print('Loaded trained demand model.')
    else:
        print('No trained model found; using base synthetic demand patterns.')

    predicted = predict_demand_for_horizon(
        model=model,
        network_json_path=str(DATA_DIR / 'network.json'),
        horizon_minutes=args.minutes,
        interval_min=args.interval,
        scenario=args.scenario,
        seed=args.seed,
    )

    sim = TransportSimulation(
        network=network,
        interval_min=args.interval,
        random_seed=args.seed,
    )

    best_schedule, best_results = feedback_optimize_schedule(
        sim=sim,
        predicted_demand_df=predicted,
        capacity_default=50,
        target_load_factor=args.target_load,
        min_headway=args.min_headway,
        max_headway=args.max_headway,
        until_min=args.minutes,
        max_iters=args.max_iters,
    )

    out_dir = OUTPUTS_DIR / 'latest'
    out_dir.mkdir(parents=True, exist_ok=True)
    best_results['events'].to_csv(out_dir / 'events.csv', index=False)
    best_results['passengers'].to_csv(out_dir / 'passengers.csv', index=False)

    print('Optimized KPIs:')
    for k, v in best_results['kpis'].items():
        print(f"  {k}: {v}")

    print('Final dynamic headways (per route per interval):')
    for r, arr in best_schedule.items():
        print(r, arr[:min(8, len(arr))], '...')


def main():
    parser = argparse.ArgumentParser(description='Digital Twin for Public Transport Scheduling')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_gen = sub.add_parser('generate-data', help='Create synthetic network and demand')
    p_gen.add_argument('--days', type=int, default=14)
    p_gen.add_argument('--interval', type=int, default=15)
    p_gen.add_argument('--seed', type=int, default=42)
    p_gen.set_defaults(func=cmd_generate_data)

    p_train = sub.add_parser('train', help='Train demand prediction model')
    p_train.add_argument('--model', choices=['rf', 'xgb'], default='rf')
    p_train.add_argument('--seed', type=int, default=42)
    p_train.set_defaults(func=cmd_train)

    p_sim = sub.add_parser('simulate', help='Run a simulation with predicted demand')
    p_sim.add_argument('--minutes', type=int, default=180)
    p_sim.add_argument('--interval', type=int, default=15)
    p_sim.add_argument('--scenario', choices=['base', 'rush_hour', 'event'], default='base')
    p_sim.add_argument('--target-load', type=float, default=0.7)
    p_sim.add_argument('--min-headway', type=float, default=4.0)
    p_sim.add_argument('--max-headway', type=float, default=20.0)
    p_sim.add_argument('--seed', type=int, default=42)
    p_sim.set_defaults(func=cmd_simulate)

    p_opt = sub.add_parser('optimize', help='Iterative feedback optimization with simulation loop')
    p_opt.add_argument('--minutes', type=int, default=180)
    p_opt.add_argument('--interval', type=int, default=15)
    p_opt.add_argument('--scenario', choices=['base', 'rush_hour', 'event'], default='rush_hour')
    p_opt.add_argument('--target-load', type=float, default=0.7)
    p_opt.add_argument('--min-headway', type=float, default=4.0)
    p_opt.add_argument('--max-headway', type=float, default=20.0)
    p_opt.add_argument('--max-iters', type=int, default=4)
    p_opt.add_argument('--seed', type=int, default=42)
    p_opt.set_defaults(func=cmd_optimize)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
