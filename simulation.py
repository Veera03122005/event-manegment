from __future__ import annotations
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import simpy
import networkx as nx


@dataclass
class Passenger:
    passenger_id: int
    route_id: str
    origin_stop: str
    dest_stop: str
    created_min: float
    boarded_min: Optional[float] = None
    alighted_min: Optional[float] = None

    @property
    def waited_min(self) -> Optional[float]:
        if self.boarded_min is None:
            return None
        return max(0.0, self.boarded_min - self.created_min)

    @property
    def in_vehicle_min(self) -> Optional[float]:
        if self.alighted_min is None or self.boarded_min is None:
            return None
        return max(0.0, self.alighted_min - self.boarded_min)


@dataclass
class Vehicle:
    vehicle_id: str
    route_id: str
    capacity: int
    speed_kmph: float
    onboard: List[Passenger] = field(default_factory=list)


@dataclass
class Route:
    route_id: str
    stops: List[str]
    speed_kmph: float
    vehicle_capacity: int


def load_network(path: str | Path) -> Dict[str, Any]:
    with open(path, 'r') as f:
        return json.load(f)


class TransportSimulation:
    def __init__(
        self,
        network: Dict[str, Any],
        interval_min: int = 15,
        random_seed: int = 42,
    ) -> None:
        self.random_seed = random_seed
        self.rng = random.Random(random_seed)
        np.random.seed(random_seed)

        self.interval_min = interval_min
        self.env = simpy.Environment()

        # Build stops and routes
        self.routes: Dict[str, Route] = {}
        self.stops: Dict[str, Dict[str, Any]] = {}
        for s in network['stops']:
            self.stops[s['id']] = s

        for r in network['routes']:
            self.routes[r['id']] = Route(
                route_id=r['id'],
                stops=r['stops'],
                speed_kmph=float(r.get('speed_kmph', 25.0)),
                vehicle_capacity=int(r.get('vehicle_capacity', 50)),
            )

        # Derived travel times between consecutive stops (km=1 by default)
        self.edge_travel_min: Dict[Tuple[str, str, str], float] = {}
        for route in self.routes.values():
            for a, b in zip(route.stops, route.stops[1:]):
                # default 1.0 km between stops
                travel_min = 60.0 * 1.0 / max(5.0, route.speed_kmph)
                self.edge_travel_min[(route.route_id, a, b)] = travel_min

        # Passenger queues per (route, stop)
        self.waiting: Dict[Tuple[str, str], List[Passenger]] = {
            (rid, stop): []
            for rid, route in self.routes.items()
            for stop in route.stops
        }

        # Metrics capture
        self.event_rows: List[Dict[str, Any]] = []
        self.passenger_rows: List[Dict[str, Any]] = []

    # ------------------------ Demand ------------------------
    def _build_rates_lookup(self, predicted_demand_df: pd.DataFrame) -> Dict[Tuple[str, str, int], float]:
        # expected columns: ['interval_index', 'route_id', 'origin_stop', 'rate_per_min']
        rates: Dict[Tuple[str, str, int], float] = {}
        for row in predicted_demand_df.itertuples(index=False):
            rid = getattr(row, 'route_id')
            stop = getattr(row, 'origin_stop')
            interval_index = int(getattr(row, 'interval_index'))
            rate = float(getattr(row, 'rate_per_min'))
            rates[(rid, stop, interval_index)] = rate
        return rates

    # ------------------------ Processes ------------------------
    def _passenger_generator(self, rid: str, stop: str, rates_lookup: Dict[Tuple[str, str, int], float], until_min: float) -> simpy.events.Event:
        passenger_seq = 0
        while self.env.now < until_min:
            interval_index = int(self.env.now // self.interval_min)
            rate = rates_lookup.get((rid, stop, interval_index), 0.0)
            if rate <= 1e-9:
                # jump to next interval boundary
                next_boundary = (interval_index + 1) * self.interval_min
                delay = max(0.0, next_boundary - self.env.now)
                yield self.env.timeout(delay)
                continue
            # Poisson process inter-arrival
            interarrival = self.rng.expovariate(rate)
            # In case interarrival skips interval boundary, cap to next boundary
            next_boundary = (interval_index + 1) * self.interval_min
            if self.env.now + interarrival > next_boundary:
                yield self.env.timeout(next_boundary - self.env.now)
                continue
            yield self.env.timeout(interarrival)
            passenger_seq += 1
            # Choose downstream destination on same route
            route = self.routes[rid]
            stop_indices = {s: i for i, s in enumerate(route.stops)}
            origin_idx = stop_indices.get(stop, 0)
            if origin_idx < len(route.stops) - 1:
                dest_candidates = route.stops[origin_idx + 1:]
            else:
                dest_candidates = [route.stops[-1]]
            dest = self.rng.choice(dest_candidates)
            p = Passenger(
                passenger_id=passenger_seq,
                route_id=rid,
                origin_stop=stop,
                dest_stop=dest,
                created_min=self.env.now,
            )
            self.waiting[(rid, stop)].append(p)

    def _vehicle_process(self, vehicle: Vehicle, until_min: float) -> simpy.events.Event:
        rid = vehicle.route_id
        route = self.routes[rid]
        stops = route.stops
        # Start at first stop
        current_index = 0
        while self.env.now < until_min:
            # Move to next stop
            next_index = (current_index + 1) % len(stops)
            a = stops[current_index]
            b = stops[next_index]
            travel_min = self.edge_travel_min.get((rid, a, b), 2.0)
            # add small random variability (+/- 10%)
            travel_min *= (0.9 + 0.2 * self.rng.random())
            yield self.env.timeout(travel_min)

            # Arrive at stop b
            # Alight first
            num_alight = 0
            remain_onboard = []
            for p in vehicle.onboard:
                if p.dest_stop == b:
                    p.alighted_min = self.env.now
                    self.passenger_rows.append({
                        'passenger_id': p.passenger_id,
                        'route_id': p.route_id,
                        'origin_stop': p.origin_stop,
                        'dest_stop': p.dest_stop,
                        'created_min': p.created_min,
                        'boarded_min': p.boarded_min,
                        'alighted_min': p.alighted_min,
                        'waited_min': p.waited_min,
                        'in_vehicle_min': p.in_vehicle_min,
                    })
                    num_alight += 1
                else:
                    remain_onboard.append(p)
            vehicle.onboard = remain_onboard

            # Board from queue at stop b
            queue = self.waiting[(rid, b)]
            space = max(0, vehicle.capacity - len(vehicle.onboard))
            num_board = 0
            if space > 0 and len(queue) > 0:
                to_board = min(space, len(queue))
                for _ in range(to_board):
                    p = queue.pop(0)
                    p.boarded_min = self.env.now
                    vehicle.onboard.append(p)
                    num_board += 1

            # Dwell time: base + per passenger
            dwell_min = 0.2 + 0.03 * (num_alight + num_board)
            yield self.env.timeout(dwell_min)

            # Log event
            self.event_rows.append({
                'time_min': self.env.now,
                'route_id': rid,
                'stop_id': b,
                'vehicle_id': vehicle.vehicle_id,
                'onboard': len(vehicle.onboard),
                'boarded': num_board,
                'alighted': num_alight,
            })

            current_index = next_index

    def _dispatcher(self, rid: str, headways_by_interval: List[float], until_min: float) -> simpy.events.Event:
        route = self.routes[rid]
        vehicle_counter = 0
        next_departure_time = 0.0
        # Ensure first vehicle starts at first stop at t=0
        yield self.env.timeout(0)
        while self.env.now < until_min:
            # create vehicle and start process
            vehicle_counter += 1
            v = Vehicle(
                vehicle_id=f"{rid}-V{vehicle_counter}",
                route_id=rid,
                capacity=route.vehicle_capacity,
                speed_kmph=route.speed_kmph,
            )
            self.env.process(self._vehicle_process(v, until_min))

            # Determine current headway based on interval index at dispatch time
            interval_index = int(self.env.now // self.interval_min)
            if interval_index >= len(headways_by_interval):
                headway = headways_by_interval[-1]
            else:
                headway = headways_by_interval[interval_index]
            headway = max(0.5, float(headway))
            yield self.env.timeout(headway)

    # ------------------------ Run ------------------------
    def run(
        self,
        headway_plan_by_route: Dict[str, List[float]],
        predicted_demand_df: pd.DataFrame,
        until_min: int,
    ) -> Dict[str, Any]:
        rates = self._build_rates_lookup(predicted_demand_df)

        # Start passenger generators for each (route, stop)
        for rid, route in self.routes.items():
            for stop in route.stops:
                self.env.process(self._passenger_generator(rid, stop, rates, until_min))

        # Start dispatchers per route
        for rid, headways in headway_plan_by_route.items():
            self.env.process(self._dispatcher(rid, headways, until_min))

        self.env.run(until=until_min)

        events = pd.DataFrame(self.event_rows)
        passengers = pd.DataFrame(self.passenger_rows)
        kpis = self._compute_kpis(events, passengers)
        return {
            'events': events,
            'passengers': passengers,
            'kpis': kpis,
        }

    def _compute_kpis(self, events: pd.DataFrame, passengers: pd.DataFrame) -> Dict[str, float]:
        kpis: Dict[str, float] = {}
        if not passengers.empty:
            kpis['wait_mean_min'] = float(passengers['waited_min'].mean())
            kpis['wait_p90_min'] = float(passengers['waited_min'].quantile(0.9))
            kpis['in_vehicle_mean_min'] = float(passengers['in_vehicle_min'].mean())
            kpis['num_trips'] = int(passengers.shape[0])
        else:
            kpis['wait_mean_min'] = float('nan')
            kpis['wait_p90_min'] = float('nan')
            kpis['in_vehicle_mean_min'] = float('nan')
            kpis['num_trips'] = 0

        if not events.empty:
            kpis['avg_occupancy'] = float(events['onboard'].mean())
            kpis['p95_occupancy'] = float(events['onboard'].quantile(0.95))
        else:
            kpis['avg_occupancy'] = float('nan')
            kpis['p95_occupancy'] = float('nan')
        return kpis
