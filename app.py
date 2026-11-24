#!/usr/bin/env python3
from flask import Flask, render_template, request, redirect, jsonify, send_file, Response
import io
import os
import json
from coordinator import Coordinator

app = Flask(__name__)

VM_CONFIGS = [
    {'name': 'vm1', 'url': 'http://192.168.92.21:5001', 'ip': '192.168.92.21'},
    {'name': 'vm2', 'url': 'http://192.168.92.22:5002', 'ip': '192.168.92.22'},
    {'name': 'vm3', 'url': 'http://192.168.92.23:5003', 'ip': '192.168.92.23'},
]

coordinator = Coordinator(VM_CONFIGS)


@app.route('/')
def index():
    return render_template('dashboard.html',
                         nodes=coordinator.get_node_status(),
                         files=coordinator.get_file_metadata())


@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return redirect('/')

    file = request.files['file']
    if file.filename == '':
        return redirect('/')

    file_data = file.read()
    try:
        result = coordinator.upload_file(file.filename, file_data)
        print(f"\nUpload complete: {result}\n")
    except Exception as e:
        print(f"\nUpload failed: {e}\n")
        return f"Upload failed: {e}", 500

    return redirect('/')


@app.route('/download/<filename>')
def download(filename):
    try:
        file_data = coordinator.download_file(filename)
        return send_file(
            io.BytesIO(file_data),
            download_name=filename,
            as_attachment=True
        )
    except Exception as e:
        return f"Error: {e}", 404


@app.route('/delete/<filename>', methods=['POST'])
def delete(filename):
    coordinator.delete_file(filename)
    return redirect('/')


@app.route('/api/nodes')
def api_nodes():
    return jsonify(coordinator.get_node_status())


@app.route('/api/files')
def api_files():
    return jsonify(coordinator.get_file_metadata())


@app.route('/api/placement/<filename>')
def api_placement(filename):
    files = coordinator.get_file_metadata()
    if filename in files:
        return jsonify({
            'filename': filename,
            'nodes': files[filename]['nodes'],
            'required_replicas': files[filename]['required_replicas'],
            'status': 'success'
        })
    return jsonify({'error': 'File not found'}), 404


@app.route('/api/model/info')
def api_model_info():
    return jsonify(coordinator.get_model_info())


@app.route('/api/placements')
def api_placements():
    return jsonify(coordinator.get_placement_log())


# ============================================
# NEW: risk-awareness API routes
# ============================================
@app.route('/api/risk')
def api_risk():
    return jsonify(coordinator.get_risk_scores())


@app.route('/api/availability')
def api_availability():
    return jsonify(coordinator.get_availability())


@app.route('/api/migrations')
def api_migrations():
    return jsonify(coordinator.get_migration_log())


@app.route('/api/overhead')
def api_overhead():
    return jsonify({'avg_replication_factor': coordinator.get_storage_overhead()})


@app.route('/api/chart-data')
def api_chart_data():
    nodes = coordinator.get_node_status()
    placements = coordinator.get_placement_log()

    node_names = list(nodes.keys())
    node_latency = [round(nodes[n]['latency'], 2) for n in node_names]
    node_cpu = [round(nodes[n]['load'], 2) for n in node_names]
    node_storage = [round(nodes[n]['storage_used_percent'], 2) for n in node_names]
    node_risk = [round(nodes[n]['risk'], 3) for n in node_names]

    chosen_counts = {n: 0 for n in node_names}
    for p in placements:
        if p['chosen'] in chosen_counts:
            chosen_counts[p['chosen']] += 1

    recent = placements[-30:]
    latency_series = [round(p['chosen_metrics']['latency'], 2) for p in recent]
    score_series = []
    for p in recent:
        m = p['chosen_metrics']
        sc = (0.35 * (m['latency'] / 1000) + 0.25 * (m['cpu'] / 100)
              + 0.2 * (m['storage_used'] / 100) + 0.2 * m.get('risk', 0))
        score_series.append(round(sc, 4))

    importances = coordinator.ml_model.training_metrics.get('feature_importances', {})

    return jsonify({
        'nodes': {
            'names': node_names,
            'latency': node_latency,
            'cpu': node_cpu,
            'storage': node_storage,
            'risk': node_risk,
        },
        'placement_distribution': chosen_counts,
        'latency_series': latency_series,
        'score_series': score_series,
        'feature_importances': importances,
        'total_placements': len(placements),
        'model_r2': coordinator.ml_model.training_metrics.get('r2', 0),
        'avg_replication_factor': coordinator.get_storage_overhead(),
        'total_migrations': len(coordinator.get_migration_log()),
    })


@app.route('/api/export/placements')
def api_export_placements():
    try:
        coordinator.export_placement_data('placement_data.json')
        with open('placement_data.json', 'r') as f:
            data = f.read()
        return Response(
            data,
            mimetype='application/json',
            headers={
                'Content-Disposition': 'attachment;filename=placement_data.json'
            }
        )
    except Exception as e:
        return f"Export failed: {e}", 500


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("Starting Web Interface")
    print("Coordinator monitoring VMs:")
    for vm in VM_CONFIGS:
        print(f"   - {vm['name']}: {vm['url']}")
    print("\nOpen browser: http://localhost:5000")
    print("=" * 60 + "\n")

    app.run(debug=False, host='0.0.0.0', port=5000)