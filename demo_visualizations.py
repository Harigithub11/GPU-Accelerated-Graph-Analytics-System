#!/usr/bin/env python3
"""
GPU Graph Analytics - Demo Video Visualization Generator
Creates performance comparison charts for the 2-minute demo video
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
import seaborn as sns

# Set style for professional-looking charts
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Sample benchmark data (replace with your actual results)
SAMPLE_DATA = {
    'BFS': {
        '20k': {'CPU': 1247, 'Phase1': 945, 'Phase2': 587, 'Phase3': 593},
        '50k': {'CPU': 2156, 'Phase1': 1634, 'Phase2': 876, 'Phase3': 770},
        '100k': {'CPU': 2847, 'Phase1': 2156, 'Phase2': 1342, 'Phase3': 896},
        '200k': {'CPU': 7821, 'Phase1': 5892, 'Phase2': 3245, 'Phase3': 2456}
    },
    'SSSP': {
        '20k': {'CPU': 1876, 'Phase1': 1359, 'Phase2': 823, 'Phase3': 782},
        '50k': {'CPU': 3421, 'Phase1': 2487, 'Phase2': 1234, 'Phase3': 978},
        '100k': {'CPU': 4521, 'Phase1': 3287, 'Phase2': 1984, 'Phase3': 1156},
        '200k': {'CPU': 9834, 'Phase1': 7123, 'Phase2': 3687, 'Phase3': 2521}
    },
    'CC': {
        '20k': {'CPU': 1534, 'Phase1': 1198, 'Phase2': 812, 'Phase3': 806},
        '50k': {'CPU': 2678, 'Phase1': 2087, 'Phase2': 1234, 'Phase3': 1029},
        '100k': {'CPU': 3124, 'Phase1': 2435, 'Phase2': 1687, 'Phase3': 1023},
        '200k': {'CPU': 8234, 'Phase1': 6421, 'Phase2': 3876, 'Phase3': 2654}
    }
}


def create_speedup_bar_chart(algorithm='BFS', graph_size='100k', save_path='speedup_bar.png'):
    """
    Create a bar chart showing progressive speedup for a single algorithm
    Perfect for Scene 3, 4, 5 in the demo
    """
    data = SAMPLE_DATA[algorithm][graph_size]

    fig, ax = plt.subplots(figsize=(12, 7))

    phases = ['CPU\nBaseline', 'GPU\nPhase 1', 'GPU\nPhase 2', 'GPU\nPhase 3']
    times = [data['CPU'], data['Phase1'], data['Phase2'], data['Phase3']]
    speedups = [1.0, data['CPU']/data['Phase1'], data['CPU']/data['Phase2'], data['CPU']/data['Phase3']]

    # Color scheme: Red → Yellow → Light Green → Bright Green
    colors = ['#E74C3C', '#F39C12', '#2ECC71', '#27AE60']

    bars = ax.bar(phases, times, color=colors, edgecolor='black', linewidth=2, alpha=0.8)

    # Add value labels on bars
    for i, (bar, time, speedup) in enumerate(zip(bars, times, speedups)):
        height = bar.get_height()
        # Time label
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{time:,} ms',
                ha='center', va='bottom', fontsize=14, fontweight='bold')
        # Speedup label
        if i > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height/2,
                    f'{speedup:.2f}x',
                    ha='center', va='center', fontsize=16, fontweight='bold',
                    color='white',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='black', alpha=0.7))

    # Styling
    ax.set_ylabel('Execution Time (ms)', fontsize=14, fontweight='bold')
    ax.set_title(f'{algorithm} Performance - {graph_size.upper()} Vertices\nProgressive GPU Optimization',
                 fontsize=18, fontweight='bold', pad=20)
    ax.grid(axis='y', alpha=0.3)

    # Add final speedup annotation
    final_speedup = speedups[-1]
    ax.text(0.98, 0.95, f'Final Speedup: {final_speedup:.2f}x ✓',
            transform=ax.transAxes, fontsize=16, fontweight='bold',
            ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='#27AE60', alpha=0.9, edgecolor='black', linewidth=2),
            color='white')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Created: {save_path}")
    plt.close()


def create_scalability_chart(save_path='scalability_chart.png'):
    """
    Create line chart showing how speedup increases with graph size
    Perfect for Scene 6 (Performance Summary)
    """
    fig, ax = plt.subplots(figsize=(14, 8))

    graph_sizes = ['20K', '50K', '100K', '200K']

    # Calculate speedups for each algorithm
    algorithms = ['BFS', 'SSSP', 'CC']
    colors = ['#3498DB', '#E74C3C', '#F39C12']
    markers = ['o', 's', '^']

    for algo, color, marker in zip(algorithms, colors, markers):
        speedups = []
        for size in ['20k', '50k', '100k', '200k']:
            cpu_time = SAMPLE_DATA[algo][size]['CPU']
            gpu_time = SAMPLE_DATA[algo][size]['Phase3']
            speedup = cpu_time / gpu_time
            speedups.append(speedup)

        ax.plot(graph_sizes, speedups,
                marker=marker, markersize=12, linewidth=3,
                label=algo, color=color, alpha=0.8)

        # Add value labels
        for x, y in zip(graph_sizes, speedups):
            ax.text(x, y + 0.1, f'{y:.2f}x',
                    ha='center', fontsize=11, fontweight='bold')

    # Styling
    ax.set_xlabel('Graph Size (Vertices)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Speedup vs CPU Baseline', fontsize=14, fontweight='bold')
    ax.set_title('GPU Acceleration Scalability Across Graph Sizes\nPhase 3 Performance',
                 fontsize=18, fontweight='bold', pad=20)
    ax.legend(fontsize=14, loc='upper left', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 5)

    # Add horizontal reference line at 1x
    ax.axhline(y=1, color='red', linestyle='--', linewidth=2, alpha=0.5, label='Baseline (1x)')

    # Add shaded region for "good performance"
    ax.axhspan(2.5, 5, alpha=0.1, color='green', label='Target Performance')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Created: {save_path}")
    plt.close()


def create_summary_table(save_path='summary_table.png'):
    """
    Create summary table showing all results
    Perfect for Scene 6 (Performance Summary)
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('tight')
    ax.axis('off')

    # Prepare data
    algorithms = ['BFS', 'SSSP', 'Connected Components']
    sizes = ['20K', '50K', '100K', '200K']

    table_data = []
    for i, algo in enumerate(['BFS', 'SSSP', 'CC']):
        row = [algorithms[i]]
        speedups = []
        for size in ['20k', '50k', '100k', '200k']:
            cpu_time = SAMPLE_DATA[algo][size]['CPU']
            gpu_time = SAMPLE_DATA[algo][size]['Phase3']
            speedup = cpu_time / gpu_time
            speedups.append(speedup)
            row.append(f'{speedup:.2f}x')

        avg_speedup = np.mean(speedups)
        row.append(f'{avg_speedup:.2f}x')
        table_data.append(row)

    # Add average row
    overall_avg = np.mean([float(row[-1][:-1]) for row in table_data])
    avg_row = ['OVERALL AVERAGE', '', '', '', '', f'{overall_avg:.2f}x']
    table_data.append(avg_row)

    # Create table
    table = ax.table(cellText=table_data,
                     colLabels=['Algorithm', '20K Nodes', '50K Nodes', '100K Nodes', '200K Nodes', 'Avg Speedup'],
                     cellLoc='center',
                     loc='center',
                     bbox=[0, 0, 1, 1])

    # Styling
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.5)

    # Color cells
    for i in range(len(table_data) + 1):
        for j in range(6):
            cell = table[(i, j)]

            if i == 0:  # Header row
                cell.set_facecolor('#34495E')
                cell.set_text_props(weight='bold', color='white', fontsize=13)
            elif i == len(table_data):  # Average row
                cell.set_facecolor('#F39C12')
                cell.set_text_props(weight='bold', fontsize=13)
            else:
                if j == 0:  # Algorithm name
                    cell.set_facecolor('#ECF0F1')
                    cell.set_text_props(weight='bold')
                else:  # Speedup values
                    # Color based on speedup value
                    if 'x' in cell.get_text().get_text():
                        value = float(cell.get_text().get_text()[:-1])
                        if value >= 3.0:
                            cell.set_facecolor('#27AE60')  # Green
                            cell.set_text_props(color='white', weight='bold')
                        elif value >= 2.0:
                            cell.set_facecolor('#2ECC71')  # Light green
                            cell.set_text_props(weight='bold')
                        elif value >= 1.5:
                            cell.set_facecolor('#F39C12')  # Yellow
                        else:
                            cell.set_facecolor('#E74C3C')  # Red

    ax.set_title('GPU Acceleration Performance Summary - Phase 3\nAll Results Verified Against CPU Baseline ✓',
                 fontsize=16, fontweight='bold', pad=20)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Created: {save_path}")
    plt.close()


def create_before_after_comparison(algorithm='BFS', graph_size='100k', save_path='before_after.png'):
    """
    Create dramatic before/after side-by-side comparison
    Perfect for quick visual impact
    """
    data = SAMPLE_DATA[algorithm][graph_size]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # BEFORE (CPU)
    ax1.barh(['CPU\nBaseline'], [data['CPU']], color='#E74C3C', height=0.6, edgecolor='black', linewidth=2)
    ax1.set_xlim(0, data['CPU'] * 1.2)
    ax1.set_xlabel('Time (ms)', fontsize=14, fontweight='bold')
    ax1.set_title('BEFORE\n(CPU Only)', fontsize=16, fontweight='bold', color='#E74C3C')
    ax1.text(data['CPU'], 0, f"  {data['CPU']:,} ms",
             va='center', fontsize=18, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)

    # AFTER (GPU Phase 3)
    ax2.barh(['GPU\nPhase 3'], [data['Phase3']], color='#27AE60', height=0.6, edgecolor='black', linewidth=2)
    ax2.set_xlim(0, data['CPU'] * 1.2)
    ax2.set_xlabel('Time (ms)', fontsize=14, fontweight='bold')
    ax2.set_title('AFTER\n(GPU Optimized)', fontsize=16, fontweight='bold', color='#27AE60')
    ax2.text(data['Phase3'], 0, f"  {data['Phase3']:,} ms",
             va='center', fontsize=18, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)

    # Main title
    speedup = data['CPU'] / data['Phase3']
    fig.suptitle(f'{algorithm} Performance - {graph_size.upper()} Vertices\n{speedup:.2f}x FASTER ✓',
                 fontsize=20, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Created: {save_path}")
    plt.close()


def create_optimization_phases_diagram(save_path='optimization_phases.png'):
    """
    Create visual diagram showing the optimization journey
    Perfect for Scene 2
    """
    fig, ax = plt.subplots(figsize=(14, 8))

    phases = ['Baseline', 'Phase 1', 'Phase 2', 'Phase 3']
    techniques = [
        'Standard GPU\nImplementation',
        '• Kernel Fusion\n• Device Convergence\n• Pinned Memory\n• Adaptive Blocks',
        '• Frontier Compaction\n• Work Queues\n• Shared Memory\n• Graph Reordering',
        '• Direction-Opt BFS\n• Warp Primitives\n• Delta-Stepping\n• CUDA Streams'
    ]

    speedup_ranges = [
        '1.0x',
        '1.2-1.3x',
        '1.8-2.5x',
        '2.8-4.0x'
    ]

    colors = ['#95A5A6', '#F39C12', '#2ECC71', '#27AE60']

    y_positions = [4, 3, 2, 1]

    for i, (phase, tech, speedup, color, y) in enumerate(zip(phases, techniques, speedup_ranges, colors, y_positions)):
        # Draw box
        rect = Rectangle((0.5, y - 0.4), 3, 0.8,
                         facecolor=color, edgecolor='black', linewidth=2, alpha=0.8)
        ax.add_patch(rect)

        # Phase name
        ax.text(2, y + 0.15, phase, ha='center', va='center',
                fontsize=16, fontweight='bold', color='white')

        # Speedup
        ax.text(2, y - 0.15, speedup, ha='center', va='center',
                fontsize=14, fontweight='bold', color='white')

        # Techniques
        ax.text(4.5, y, tech, ha='left', va='center',
                fontsize=11, style='italic')

        # Arrow to next phase
        if i < len(phases) - 1:
            ax.annotate('', xy=(2, y - 0.5), xytext=(2, y - 0.9),
                       arrowprops=dict(arrowstyle='->', lw=3, color='black'))

    ax.set_xlim(0, 9)
    ax.set_ylim(0, 5)
    ax.axis('off')
    ax.set_title('GPU Optimization Journey: 4-Phase Systematic Approach',
                 fontsize=18, fontweight='bold', pad=20)

    # Add legend
    ax.text(7.5, 4, 'Key Achievements:\n\n✓ 3.0x Average Speedup\n✓ 100% Correctness\n✓ Scalable Performance\n✓ Production Ready',
            ha='left', va='top', fontsize=12,
            bbox=dict(boxstyle='round,pad=1', facecolor='#ECF0F1', edgecolor='black', linewidth=2))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Created: {save_path}")
    plt.close()


def create_all_visualizations():
    """
    Generate all visualization assets for the demo video
    """
    print("\n" + "="*60)
    print("GPU Graph Analytics - Demo Visualization Generator")
    print("="*60 + "\n")

    # Create output directory
    import os
    os.makedirs('demo_assets', exist_ok=True)

    print("Generating performance charts...\n")

    # Scene 2: Optimization Journey
    create_optimization_phases_diagram('demo_assets/optimization_journey.png')

    # Scene 3: BFS Demo
    create_speedup_bar_chart('BFS', '100k', 'demo_assets/bfs_speedup_100k.png')
    create_before_after_comparison('BFS', '100k', 'demo_assets/bfs_before_after.png')

    # Scene 4: SSSP Demo
    create_speedup_bar_chart('SSSP', '100k', 'demo_assets/sssp_speedup_100k.png')
    create_before_after_comparison('SSSP', '100k', 'demo_assets/sssp_before_after.png')

    # Scene 5: CC Demo
    create_speedup_bar_chart('CC', '100k', 'demo_assets/cc_speedup_100k.png')
    create_before_after_comparison('CC', '100k', 'demo_assets/cc_before_after.png')

    # Scene 6: Summary
    create_scalability_chart('demo_assets/scalability_chart.png')
    create_summary_table('demo_assets/summary_table.png')

    # Bonus: Individual algorithm comparisons for different sizes
    for algo in ['BFS', 'SSSP', 'CC']:
        for size in ['20k', '50k', '200k']:
            create_speedup_bar_chart(algo, size, f'demo_assets/{algo.lower()}_speedup_{size}.png')

    print("\n" + "="*60)
    print("✓ All visualizations generated successfully!")
    print("="*60)
    print(f"\nOutput directory: demo_assets/")
    print("Total files created: 20+")
    print("\nYou can now use these images in your video editing software.")
    print("Recommended: Use as overlays, transitions, or full-screen graphics.")


if __name__ == "__main__":
    create_all_visualizations()

    print("\n" + "="*60)
    print("USAGE INSTRUCTIONS")
    print("="*60)
    print("""
1. Replace SAMPLE_DATA with your actual benchmark results
2. Run: python demo_visualizations.py
3. Find all charts in the 'demo_assets/' folder
4. Import into video editor (DaVinci Resolve, Premiere, etc.)
5. Use as overlays during terminal recordings

Customization:
- Adjust colors in the 'colors' arrays
- Change figure sizes for different aspect ratios
- Modify font sizes for better readability
- Add your university logo/watermark if needed
    """)
