"""
Generate publication-quality graphs from placement_data.json.
Run this after exporting placement data from the dashboard.
"""

import json
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving files
import matplotlib.pyplot as plt
import numpy as np
import os


# ============================================================
# STYLING
# ============================================================
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

COLORS = {
    'primary': '#1a237e',
    'secondary': '#5c6bc0',
    'green': '#2e7d32',
    'orange': '#ef6c00',
    'red': '#c62828',
    'purple': '#6a1b9a',
    'teal': '#00838f',
}


# ============================================================
# LOAD DATA
# ============================================================
def load_data(filepath='placement_data.json'):
    if not os.path.exists(filepath):
        print(f"\n❌ No data file found at {filepath}")
        print("\n📥 HOW TO GET THE DATA:")
        print("   1. Start the app: py app.py")
        print("   2. Open: http://localhost:5000")
        print("   3. Upload 20-30 files via the dashboard")
        print("   4. In browser, open: http://localhost:5000/api/export/placements")
        print("   5. Move the downloaded placement_data.json to C:\\Users\\sdp\\")
        print("   6. Run this script again: py generate_graphs.py\n")
        return None
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    if not data.get('placements'):
        print("\n⚠️ No placements found in data file.")
        print("   Upload some files first via the dashboard!\n")
        return None
    
    return data


# ============================================================
# GRAPH 1: Placement Distribution
# ============================================================
def plot_placement_distribution(data):
    """Bar chart: how many times each node was chosen."""
    placements = data['placements']
    nodes = list(data['nodes'].keys())
    
    counts = {n: 0 for n in nodes}
    for p in placements:
        if p['chosen'] in counts:
            counts[p['chosen']] += 1
    
    fig, ax = plt.subplots(figsize=(8, 5))
    node_names = list(counts.keys())
    values = list(counts.values())
    
    bars = ax.bar(node_names, values,
                  color=[COLORS['primary'], COLORS['green'], COLORS['orange']][:len(node_names)],
                  edgecolor='black', linewidth=1.2)
    
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.2,
                f'{val}', ha='center', va='bottom',
                fontsize=13, fontweight='bold')
    
    ax.set_title('Placement Distribution: How Often Each Node Was Chosen',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Storage Node', fontsize=12)
    ax.set_ylabel('Number of Placements', fontsize=12)
    ax.set_ylim(0, max(values) * 1.2 if values else 1)
    
    plt.tight_layout()
    plt.savefig('graph_1_placement_distribution.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("✅ Saved graph_1_placement_distribution.png")


# ============================================================
# GRAPH 2: Latency Over Time
# ============================================================
def plot_latency_over_time(data):
    """Line chart: latency of chosen node over placements."""
    placements = data['placements']
    latencies = [p['chosen_metrics']['latency'] for p in placements]
    
    fig, ax = plt.subplots(figsize=(11, 5))
    x = range(1, len(latencies) + 1)
    
    ax.plot(x, latencies, marker='o', color=COLORS['primary'],
            linewidth=2, markersize=7, markerfacecolor='white',
            markeredgewidth=2, label='Latency of Chosen Node')
    
    avg = np.mean(latencies)
    ax.axhline(y=avg, color=COLORS['red'], linestyle='--',
               linewidth=1.5, label=f'Average: {avg:.2f} ms')
    
    ax.fill_between(x, latencies, avg, alpha=0.1, color=COLORS['primary'])
    
    ax.set_title('Latency of Chosen Node Over Time',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Placement Number', fontsize=12)
    ax.set_ylabel('Latency (ms)', fontsize=12)
    ax.legend(loc='best', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('graph_2_latency_over_time.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("✅ Saved graph_2_latency_over_time.png")


# ============================================================
# GRAPH 3: Feature Importance
# ============================================================
def plot_feature_importance(data):
    """Horizontal bar chart: ML feature importances."""
    metrics = data.get('training_metrics', {})
    imp = metrics.get('feature_importances', {})
    
    if not imp:
        print("⚠️ No feature importance data available")
        return
    
    # Pretty names
    name_map = {
        'latency': 'Latency',
        'cpu': 'CPU Load',
        'storage_used': 'Storage Used',
        'free_storage': 'Free Storage',
        'file_size': 'File Size',
    }
    
    items = sorted(imp.items(), key=lambda x: x[1], reverse=True)
    names = [name_map.get(k, k) for k, _ in items]
    values = [v for _, v in items]
    
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [COLORS['primary'] if v == max(values) else COLORS['secondary'] 
              for v in values]
    
    bars = ax.barh(names, values, color=colors,
                   edgecolor='black', linewidth=1.2)
    
    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', fontsize=11, fontweight='bold')
    
    ax.set_title('ML Model: Feature Importances',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.25 if values else 1)
    
    plt.tight_layout()
    plt.savefig('graph_3_feature_importance.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("✅ Saved graph_3_feature_importance.png")


# ============================================================
# GRAPH 4: Placement Quality Over Time
# ============================================================
def plot_quality_over_time(data):
    """Line chart: composite score of each placement."""
    placements = data['placements']
    
    scores = []
    for p in placements:
        m = p['chosen_metrics']
        sc = 0.4 * (m['latency'] / 1000) + 0.3 * (m['cpu'] / 100) + 0.3 * (m['storage_used'] / 100)
        scores.append(sc)
    
    fig, ax = plt.subplots(figsize=(11, 5))
    x = range(1, len(scores) + 1)
    
    ax.plot(x, scores, marker='s', color=COLORS['green'],
            linewidth=2, markersize=7, markerfacecolor='white',
            markeredgewidth=2, label='Placement Quality Score')
    
    avg = np.mean(scores)
    ax.axhline(y=avg, color=COLORS['red'], linestyle='--',
               linewidth=1.5, label=f'Mean: {avg:.4f}')
    
    ax.fill_between(x, scores, avg, alpha=0.1, color=COLORS['green'])
    
    ax.set_title('Placement Quality Score Over Time (Lower = Better)',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Placement Number', fontsize=12)
    ax.set_ylabel('Composite Score', fontsize=12)
    ax.legend(loc='best', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('graph_4_quality_over_time.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("✅ Saved graph_4_quality_over_time.png")


# ============================================================
# GRAPH 5: Node Metrics Comparison
# ============================================================
def plot_node_metrics(data):
    """Grouped bar: latency, CPU, storage for each node."""
    nodes = data['nodes']
    names = list(nodes.keys())
    
    latencies = [nodes[n]['latency'] for n in names]
    cpus = [nodes[n]['load'] for n in names]
    storages = [nodes[n]['storage_used_percent'] for n in names]
    
    x = np.arange(len(names))
    width = 0.27
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    bars1 = ax.bar(x - width, latencies, width, label='Latency (ms)',
                   color=COLORS['primary'], edgecolor='black')
    bars2 = ax.bar(x, cpus, width, label='CPU (%)',
                   color=COLORS['orange'], edgecolor='black')
    bars3 = ax.bar(x + width, storages, width, label='Storage Used (%)',
                   color=COLORS['purple'], edgecolor='black')
    
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1,
                    f'{h:.1f}', ha='center', va='bottom', fontsize=9)
    
    ax.set_title('Node Metrics Comparison',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel('Value', fontsize=12)
    ax.legend(loc='best', fontsize=11)
    ax.set_ylim(0, max(max(latencies), max(cpus), max(storages)) * 1.2)
    
    plt.tight_layout()
    plt.savefig('graph_5_node_metrics.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("✅ Saved graph_5_node_metrics.png")


# ============================================================
# GRAPH 6: Node Chosen per File Size (Scatter)
# ============================================================
def plot_size_vs_choice(data):
    """Scatter: does file size affect which node is chosen?"""
    placements = data['placements']
    nodes = list(data['nodes'].keys())
    
    node_colors = {
        nodes[i]: [COLORS['primary'], COLORS['green'], COLORS['orange'], COLORS['purple']][i % 4]
        for i in range(len(nodes))
    }
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    for node in nodes:
        sizes = [p['file_size_mb'] for p in placements if p['chosen'] == node]
        scores = []
        for p in placements:
            if p['chosen'] == node:
                m = p['chosen_metrics']
                sc = 0.4 * (m['latency'] / 1000) + 0.3 * (m['cpu'] / 100) + 0.3 * (m['storage_used'] / 100)
                scores.append(sc)
        
        if sizes:
            ax.scatter(sizes, scores, s=100, alpha=0.7,
                       color=node_colors[node], label=node,
                       edgecolor='black', linewidth=1)
    
    ax.set_title('File Size vs. Placement Quality by Node',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('File Size (MB)', fontsize=12)
    ax.set_ylabel('Placement Quality Score (lower = better)', fontsize=12)
    ax.legend(title='Chosen Node', loc='best', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('graph_6_size_vs_quality.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("✅ Saved graph_6_size_vs_quality.png")


# ============================================================
# SUMMARY STATS
# ============================================================
def print_summary(data):
    placements = data['placements']
    metrics = data.get('training_metrics', {})
    
    print("\n" + "="*60)
    print("📊 SUMMARY STATISTICS")
    print("="*60)
    
    print(f"\n🤖 ML Model:")
    print(f"   R² Score:      {metrics.get('r2', 0):.4f}")
    print(f"   MSE:           {metrics.get('mse', 0):.5f}")
    
    print(f"\n📦 Placements:")
    print(f"   Total:         {len(placements)}")
    
    if placements:
        latencies = [p['chosen_metrics']['latency'] for p in placements]
        cpus = [p['chosen_metrics']['cpu'] for p in placements]
        storages = [p['chosen_metrics']['storage_used'] for p in placements]
        sizes = [p['file_size_mb'] for p in placements]
        
        scores = [0.4*(l/1000) + 0.3*(c/100) + 0.3*(s/100)
                  for l, c, s in zip(latencies, cpus, storages)]
        
        print(f"   Avg Latency:   {np.mean(latencies):.2f} ms")
        print(f"   Avg CPU:       {np.mean(cpus):.2f} %")
        print(f"   Avg Storage:   {np.mean(storages):.2f} %")
        print(f"   Avg Score:     {np.mean(scores):.4f}")
        print(f"   Avg File Size: {np.mean(sizes):.2f} MB")
        
        print(f"\n🎯 Node Selection Distribution:")
        for node in data['nodes'].keys():
            count = sum(1 for p in placements if p['chosen'] == node)
            pct = 100 * count / len(placements) if placements else 0
            bar = '█' * int(pct / 3)
            print(f"   {node}: {count:3d} ({pct:5.1f}%) {bar}")
    
    print("\n" + "="*60 + "\n")


# ============================================================
# MAIN
# ============================================================
def main():
    print("\n" + "="*60)
    print("📊 GENERATING REPORT GRAPHS")
    print("="*60)
    
    data = load_data()
    if not data:
        return
    
    print(f"\n✅ Loaded {len(data['placements'])} placements\n")
    
    plot_placement_distribution(data)
    plot_latency_over_time(data)
    plot_feature_importance(data)
    plot_quality_over_time(data)
    plot_node_metrics(data)
    plot_size_vs_choice(data)
    
    print_summary(data)
    
    print("✅ All graphs generated successfully!\n")
    print("📁 Files created in C:\\Users\\sdp\\:")
    print("   - graph_1_placement_distribution.png")
    print("   - graph_2_latency_over_time.png")
    print("   - graph_3_feature_importance.png")
    print("   - graph_4_quality_over_time.png")
    print("   - graph_5_node_metrics.png")
    print("   - graph_6_size_vs_quality.png")
    print()


if __name__ == '__main__':
    main()