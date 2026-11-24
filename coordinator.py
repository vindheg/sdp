#!/usr/bin/env python3
import requests
import time
import json
import os
import math
from threading import Thread, Lock
from collections import deque
import socket
from ml_model import MLPlacementModel


class Coordinator:
    # Weights for the risk score (must sum to 1.0)
    RISK_WEIGHTS = {
        'latency': 0.20,
        'cpu': 0.20,
        'memory': 0.15,
        'storage': 0.20,
        'heartbeat': 0.25,
    }

    THETA_CRITICAL = 0.35   # risk threshold that triggers proactive migration
    R_MIN = 1               # minimum replication factor
    R_MAX = 3               # maximum replication factor

    def __init__(self, node_configs):
        self.nodes = {}
        for node in node_configs:
            self.nodes[node['name']] = {
                'url': node['url'],
                'alive': False,
                'latency': 0,
                'load': 0,
                'memory': 0,
                'storage_free': 0,
                'total_storage': 0,
                'storage_used_percent': 0,
                'ip': node.get('ip', 'unknown'),
                'risk': 0.0,
                'heartbeat_history': deque(maxlen=20),
            }

        self.file_metadata = {}
        self.lock = Lock()
        self.migration_log = []

        print("\nInitializing ML placement model...")
        self.ml_model = MLPlacementModel()
        if not self.ml_model.is_trained:
            print("   Training new model...")
            self.ml_model.train()
        else:
            print("   Existing model loaded")

        self.placement_log = []

        self.monitor_thread = Thread(target=self._monitor_nodes, daemon=True)
        self.monitor_thread.start()
        print(f"Coordinator initialized with {len(self.nodes)} nodes\n")

    # ============================================================
    # RISK SCORE
    # ============================================================
    def _compute_risk(self, node_name):
        info = self.nodes[node_name]

        if not info['alive']:
            return 1.0

        latency_norm = min(info['latency'] / 1000.0, 1.0)
        cpu_norm = min(info['load'] / 100.0, 1.0)
        mem_norm = min(info.get('memory', 0) / 100.0, 1.0)
        storage_norm = min(info['storage_used_percent'] / 100.0, 1.0)

        hb_history = info['heartbeat_history']
        heartbeat_miss_rate = (sum(hb_history) / len(hb_history)) if hb_history else 0.0

        risk = (
            self.RISK_WEIGHTS['latency'] * latency_norm +
            self.RISK_WEIGHTS['cpu'] * cpu_norm +
            self.RISK_WEIGHTS['memory'] * mem_norm +
            self.RISK_WEIGHTS['storage'] * storage_norm +
            self.RISK_WEIGHTS['heartbeat'] * heartbeat_miss_rate
        )
        return min(max(risk, 0.0), 1.0)

    # ============================================================
    # ML-BASED PLACEMENT
    # ============================================================
    def select_best_node(self, file_size, exclude=None):
        exclude = exclude or set()
        with self.lock:
            file_size_mb = file_size / (1024 * 1024)

            eligible = []
            for name, info in self.nodes.items():
                if name in exclude:
                    continue
                if not info['alive']:
                    print(f"   Node {name} is dead, skipping...")
                    continue
                if info['storage_free'] < file_size * 1.2:
                    print(f"   Node {name} insufficient storage, skipping...")
                    continue
                eligible.append({'name': name, **info})

            if not eligible:
                raise Exception("No available nodes with sufficient storage!")

            best_node, all_scores = self.ml_model.select_best_node(eligible, file_size_mb)

            self.placement_log.append({
                'timestamp': time.time(),
                'file_size_mb': file_size_mb,
                'candidates': all_scores,
                'chosen': best_node['name'],
                'chosen_metrics': {
                    'latency': best_node['latency'],
                    'cpu': best_node['load'],
                    'storage_used': best_node['storage_used_percent'],
                    'free_storage_gb': best_node['storage_free'] / (1024 ** 3),
                    'risk': best_node['risk'],
                }
            })

            print(f"\nML Placement Decision:")
            print(f"   File size: {file_size_mb:.2f} MB")
            for s in sorted(all_scores, key=lambda x: x['score']):
                marker = " <== CHOSEN" if s['node'] == best_node['name'] else ""
                print(f"   - {s['node']}: score={s['score']:.4f} risk={s['risk']:.2f}{marker}")

            return best_node['name']

    # ============================================================
    # ADAPTIVE REPLICATION FACTOR
    # ============================================================
    def _compute_replication_factor(self, node_names):
        with self.lock:
            risks = [self.nodes[n]['risk'] for n in node_names if n in self.nodes]
        if not risks:
            return self.R_MIN
        avg_risk = sum(risks) / len(risks)
        r = self.R_MIN + math.ceil((self.R_MAX - self.R_MIN) * avg_risk)
        return min(max(r, self.R_MIN), self.R_MAX)

    def upload_file(self, filename, file_data):
        file_size = len(file_data)
        primary_node = self.select_best_node(file_size)

        alive_nodes = [n for n, info in self.nodes.items() if info['alive']]
        required_replicas = self._compute_replication_factor(alive_nodes)

        self._upload_to_node(primary_node, filename, file_data)

        replicas = self._select_replica_nodes(primary_node, count=required_replicas - 1)

        for replica_node in replicas:
            self._upload_to_node(replica_node, filename, file_data)

        with self.lock:
            self.file_metadata[filename] = {
                'nodes': [primary_node] + replicas,
                'required_replicas': required_replicas,
            }

        return {
            'filename': filename,
            'primary': primary_node,
            'replicas': replicas,
            'total_nodes': [primary_node] + replicas,
            'required_replicas': required_replicas,
        }

    def download_file(self, filename):
        if filename not in self.file_metadata:
            raise Exception("File not found")

        nodes_with_file = self.file_metadata[filename]['nodes']

        for node_name in nodes_with_file:
            if self.nodes[node_name]['alive']:
                print(f"Downloading {filename} from {node_name}")
                return self._download_from_node(node_name, filename)

        raise Exception("No available nodes with this file!")

    def delete_file(self, filename):
        if filename not in self.file_metadata:
            return

        nodes = self.file_metadata[filename]['nodes']
        for node_name in nodes:
            self._delete_from_node(node_name, filename)

        with self.lock:
            del self.file_metadata[filename]

    def _select_replica_nodes(self, primary_node, count):
        with self.lock:
            candidates = [
                name for name, info in self.nodes.items()
                if name != primary_node and info['alive']
            ]

            if len(candidates) < count:
                count = len(candidates)
                print(f"Not enough nodes for {count} replicas, using {count}")

            candidates.sort(key=lambda n: self.nodes[n]['risk'])
            return candidates[:count]

    def _upload_to_node(self, node_name, filename, file_data):
        url = f"{self.nodes[node_name]['url']}/upload/{filename}"
        files = {'file': (filename, file_data)}
        try:
            response = requests.post(url, files=files, timeout=10)
            if response.status_code == 200:
                print(f"   Uploaded to {node_name}")
            else:
                print(f"   Failed to upload to {node_name}: {response.text}")
        except Exception as e:
            print(f"   Error uploading to {node_name}: {e}")
            raise

    def _download_from_node(self, node_name, filename):
        url = f"{self.nodes[node_name]['url']}/download/{filename}"
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                return response.content
            else:
                raise Exception(f"Download failed: {response.text}")
        except Exception as e:
            print(f"Error downloading from {node_name}: {e}")
            raise

    def _delete_from_node(self, node_name, filename):
        url = f"{self.nodes[node_name]['url']}/delete/{filename}"
        try:
            requests.delete(url, timeout=10)
        except Exception as e:
            print(f"Could not delete from {node_name}: {e}")

    # ============================================================
    # MONITORING LOOP
    # ============================================================
    def _monitor_nodes(self):
        while True:
            for node_name, node_info in self.nodes.items():
                try:
                    start_time = time.time()
                    response = requests.get(f"{node_info['url']}/health", timeout=3)
                    end_time = time.time()

                    if response.status_code == 200:
                        data = response.json()
                        with self.lock:
                            self.nodes[node_name]['alive'] = True
                            self.nodes[node_name]['latency'] = (end_time - start_time) * 1000
                            self.nodes[node_name]['load'] = data.get('cpu_load', 0)
                            self.nodes[node_name]['memory'] = data.get('memory_used_percent', 0)
                            self.nodes[node_name]['storage_free'] = data.get('available_storage', 0)
                            self.nodes[node_name]['total_storage'] = data.get('total_storage', 0)
                            self.nodes[node_name]['storage_used_percent'] = data.get('storage_used_percent', 0)
                            self.nodes[node_name]['heartbeat_history'].append(0)
                    else:
                        with self.lock:
                            self.nodes[node_name]['alive'] = False
                            self.nodes[node_name]['heartbeat_history'].append(1)

                except Exception:
                    with self.lock:
                        self.nodes[node_name]['alive'] = False
                        self.nodes[node_name]['heartbeat_history'].append(1)

                with self.lock:
                    self.nodes[node_name]['risk'] = self._compute_risk(node_name)

            self._check_and_recover()
            self._check_proactive_migration()
            time.sleep(5)

    # ============================================================
    # REACTIVE RECOVERY
    # ============================================================
    def _check_and_recover(self):
        with self.lock:
            for filename, meta in list(self.file_metadata.items()):
                nodes = meta['nodes']
                required = meta['required_replicas']
                alive_nodes = [n for n in nodes if self.nodes[n]['alive']]

                if len(alive_nodes) >= required:
                    continue

                dead_nodes = [n for n in nodes if not self.nodes[n]['alive']]
                print(f"\n🔄 REACTIVE RECOVERY: {filename}")
                print(f"   Alive replicas: {len(alive_nodes)}/{required}")
                print(f"   Dead replicas:  {dead_nodes}")

                if not alive_nodes:
                    print(f"   ❌ No alive replicas left for {filename}! Cannot recover.")
                    continue

                try:
                    file_data = self._download_from_node(alive_nodes[0], filename)
                    file_size = len(file_data)

                    existing_nodes = set(nodes)
                    candidates = [
                        {'name': n, **self.nodes[n]}
                        for n in self.nodes
                        if n not in existing_nodes and self.nodes[n]['alive']
                    ]

                    if not candidates:
                        print(f"   ❌ No available nodes for recovery!")
                        continue

                    file_size_mb = file_size / (1024 * 1024)
                    best_node, all_scores = self.ml_model.select_best_node(
                        candidates, file_size_mb
                    )

                    print(f"   🤖 ML Recovery Decision:")
                    for s in sorted(all_scores, key=lambda x: x['score']):
                        marker = " ✅ CHOSEN" if s['node'] == best_node['name'] else ""
                        print(f"      • {s['node']}: score={s['score']:.4f}{marker}")

                    self._upload_to_node(best_node['name'], filename, file_data)
                    self.file_metadata[filename]['nodes'] = alive_nodes + [best_node['name']]

                    self.migration_log.append({
                        'timestamp': time.time(),
                        'type': 'recovery',
                        'filename': filename,
                        'dead_nodes': dead_nodes,
                        'new_node': best_node['name'],
                        'ml_score': next(s['score'] for s in all_scores if s['node'] == best_node['name']),
                    })

                    print(f"   ✅ Recovered on {best_node['name']}")
                    print(f"   New replica set: {self.file_metadata[filename]['nodes']}")

                except Exception as e:
                    print(f"   ❌ Recovery failed: {e}")

    # ============================================================
    # PROACTIVE MIGRATION — WITH FULL DEBUG OUTPUT
    # ============================================================
    def _check_proactive_migration(self):
        with self.lock:
            # ============ DEBUG: Show current state ============
            if self.file_metadata:
                risks = {n: round(i['risk'], 3) for n, i in self.nodes.items() if i['alive']}
                risky_nodes = [n for n, r in risks.items() if r >= self.THETA_CRITICAL]
                print(f"[MIGRATION] THETA={self.THETA_CRITICAL} | Risks: {risks} | Risky: {risky_nodes}")

            for filename, meta in list(self.file_metadata.items()):
                nodes = meta['nodes']
                required = meta['required_replicas']

                for node_name in list(nodes):
                    node_info = self.nodes.get(node_name)
                    if not node_info or not node_info['alive']:
                        continue
                    if node_info['risk'] < self.THETA_CRITICAL:
                        continue

                    print(f"[MIGRATION] Checking {filename} | node={node_name} | risk={node_info['risk']:.3f}")

                    # Find safe targets
                    safe_targets = [
                        n for n in self.nodes
                        if n != node_name
                        and self.nodes[n]['alive']
                        and self.nodes[n]['risk'] < self.THETA_CRITICAL
                    ]
                    print(f"[MIGRATION]   safe_targets = {safe_targets}")

                    if not safe_targets:
                        print(f"[MIGRATION]   ❌ No safe targets — skipping")
                        continue

                    # Safe targets that already have the file
                    safe_replicas_in_set = [n for n in nodes if n in safe_targets]
                    print(f"[MIGRATION]   safe_replicas_in_set = {safe_replicas_in_set} (need {required})")

                    # CASE A: enough safe replicas without the risky node
                    if len(safe_replicas_in_set) >= required:
                        self._delete_from_node(node_name, filename)
                        nodes.remove(node_name)

                        self.migration_log.append({
                            'timestamp': time.time(),
                            'type': 'proactive_migration',
                            'filename': filename,
                            'from_node': node_name,
                            'to_node': safe_replicas_in_set[0],
                            'risk_at_migration': node_info['risk'],
                            'ml_score': None,
                            'note': 'already_replicated',
                        })
                        print(f"   🛡️ PROACTIVE MIGRATION: Removed {filename} from risky {node_name} "
                              f"(risk={node_info['risk']:.2f}, already on {safe_replicas_in_set[0]})")
                        continue

                    # CASE B: need to create new replica on safe target
                    candidates = [
                        {'name': n, **self.nodes[n]}
                        for n in safe_targets
                        if n not in nodes
                    ]
                    print(f"[MIGRATION]   Case B candidates = {[c['name'] for c in candidates]}")

                    if not candidates:
                        print(f"[MIGRATION]   ❌ No new candidates — skipping")
                        continue

                    try:
                        file_data = self._download_from_node(node_name, filename)
                        file_size_mb = len(file_data) / (1024 * 1024)

                        best_node, all_scores = self.ml_model.select_best_node(
                            candidates, file_size_mb
                        )

                        self._upload_to_node(best_node['name'], filename, file_data)
                        nodes.append(best_node['name'])

                        if node_name in nodes:
                            nodes.remove(node_name)

                        self.migration_log.append({
                            'timestamp': time.time(),
                            'type': 'proactive_migration',
                            'filename': filename,
                            'from_node': node_name,
                            'to_node': best_node['name'],
                            'risk_at_migration': node_info['risk'],
                            'ml_score': next(s['score'] for s in all_scores if s['node'] == best_node['name']),
                        })
                        print(f"   🛡️ PROACTIVE MIGRATION: {filename} moved {node_name} → {best_node['name']} "
                              f"(risk={node_info['risk']:.2f})")

                    except Exception as e:
                        print(f"   ❌ Proactive migration failed for {filename}: {e}")

    # ============================================================
    # API HELPERS
    # ============================================================
    def get_node_status(self):
        return self.nodes

    def get_file_metadata(self):
        return self.file_metadata

    def get_placement_log(self):
        return self.placement_log

    def get_migration_log(self):
        return self.migration_log

    def get_model_info(self):
        return {
            'is_trained': self.ml_model.is_trained,
            'training_metrics': self.ml_model.training_metrics,
            'total_placements': len(self.placement_log),
        }

    def get_risk_scores(self):
        return {name: info['risk'] for name, info in self.nodes.items()}

    def get_availability(self):
        result = {}
        for filename, meta in self.file_metadata.items():
            alive = sum(1 for n in meta['nodes'] if self.nodes[n]['alive'])
            required = meta['required_replicas']
            result[filename] = round((alive / required) * 100, 1) if required else 0.0
        return result

    def get_storage_overhead(self):
        if not self.file_metadata:
            return 0.0
        total_r = sum(meta['required_replicas'] for meta in self.file_metadata.values())
        return round(total_r / len(self.file_metadata), 2)

    def export_placement_data(self, filepath='placement_data.json'):
        with open(filepath, 'w') as f:
            json.dump({
                'placements': self.placement_log,
                'migrations': self.migration_log,
                'training_metrics': self.ml_model.training_metrics,
                'nodes': self.nodes,
            }, f, indent=2, default=str)
        print(f"Exported {len(self.placement_log)} placements to {filepath}")