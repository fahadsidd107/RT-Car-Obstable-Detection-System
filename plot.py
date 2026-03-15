import os
import sys
import collections
import serial
from serial.tools import list_ports
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

# ============================================================================
# CONFIGURATION
# ============================================================================

PORT = "COM5"  # Change to your port (e.g., "COM5" on Windows, "/dev/ttyACM0" on Linux)
BAUD = 115200
WINDOW = 200  # Increased for better visualization
YMAX = 100    # cm range
UPDATE_INTERVAL_MS = 50

# Auto-detect port if not specified
if PORT is None:
    PORT = next((p.device for p in list_ports.comports()
                 if "ST" in p.description or "Nucleo" in p.description), None)
    if not PORT:
        raise SystemExit("No Nucleo/STM COM port found. Set PORT manually.")

# ============================================================================
# STATE CONSTANTS
# ============================================================================

STATE_OK = 0
STATE_SUSPECT = 1
STATE_FAULTY = 2

MODE_OK = 0
MODE_DEGRADED = 1
MODE_SAFE = 2

STATE_COLORS = {STATE_OK: 'green', STATE_SUSPECT: 'orange', STATE_FAULTY: 'red'}
MODE_COLORS = {MODE_OK: 'green', MODE_DEGRADED: 'yellow', MODE_SAFE: 'red'}

# ============================================================================
# DATA BUFFERS
# ============================================================================

labels = ["FL", "FR", "ML", "MR"]

# Raw sensor data
raw_data = {k: collections.deque([0.0] * WINDOW, maxlen=WINDOW) for k in labels}
current_raw = {k: 0.0 for k in labels}

# Sensor states
state_data = {k: collections.deque([STATE_OK] * WINDOW, maxlen=WINDOW) for k in labels}
current_states = {k: STATE_OK for k in labels}

# Fusion and estimation
min_distance = collections.deque([0.0] * WINDOW, maxlen=WINDOW)
alpha_beta_distance = collections.deque([0.0] * WINDOW, maxlen=WINDOW)
velocity = collections.deque([0.0] * WINDOW, maxlen=WINDOW)

# Risk and mode
risk = collections.deque([0] * WINDOW, maxlen=WINDOW)
mode = collections.deque([MODE_OK] * WINDOW, maxlen=WINDOW)

# Metrics
latency_history = collections.deque([0.0] * 100, maxlen=100)
current_latency = 0.0
current_utilization = 0.0
current_dc = 0.0

# Task metrics
task_wcet = {}
task_misses = {}

# ============================================================================
# SERIAL CONNECTION
# ============================================================================

try:
    ser = serial.Serial(PORT, BAUD, timeout=0.01)
    print(f"Connected to {PORT} at {BAUD} baud")
except Exception as e:
    print(f"Error opening serial port: {e}")
    sys.exit(1)

# ============================================================================
# FIGURE SETUP - OPTIMIZED LAYOUT
# ============================================================================

fig = plt.figure(figsize=(18, 12))
fig.suptitle('Real-Time Obstacle Detection System - ISO 26262 Compliant (Ultrasonic Only)', 
             fontsize=16, fontweight='bold')

# Row 1: Individual Ultrasonic Sensors
ax_fl = fig.add_subplot(3, 4, 1)
ax_fr = fig.add_subplot(3, 4, 2)
ax_ml = fig.add_subplot(3, 4, 3)
ax_mr = fig.add_subplot(3, 4, 4)

sensor_axes = {"FL": ax_fl, "FR": ax_fr, "ML": ax_ml, "MR": ax_mr}
sensor_lines = {}

for name, ax in sensor_axes.items():
    line, = ax.plot([], [], lw=2, color='blue')
    sensor_lines[name] = line
    ax.set_ylim(0, YMAX)
    ax.set_xlim(0, WINDOW)
    ax.set_title(f"{name} Sensor", fontweight='bold')
    ax.set_ylabel("Distance (cm)")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=20, color='r', linestyle='--', alpha=0.3, label='Critical')
    ax.axhline(y=40, color='orange', linestyle='--', alpha=0.3, label='Warning')

# Row 2: Minimum Distance and Alpha-Beta Filtered
ax_fusion = fig.add_subplot(3, 4, 5)
line_min, = ax_fusion.plot([], [], 'm:', lw=2, label='Min Distance (Raw)')
line_ab, = ax_fusion.plot([], [], 'b-', lw=2, label='Alpha-Beta Filtered')
ax_fusion.set_ylim(0, YMAX)
ax_fusion.set_xlim(0, WINDOW)
ax_fusion.set_title('Sensor Fusion (Ultrasonic)', fontweight='bold')
ax_fusion.set_ylabel("Distance (cm)")
ax_fusion.grid(True, alpha=0.3)
ax_fusion.legend(loc='upper right')

ax_velocity = fig.add_subplot(3, 4, 6)
line_vel, = ax_velocity.plot([], [], 'purple', lw=2)
ax_velocity.set_ylim(-200, 200)
ax_velocity.set_xlim(0, WINDOW)
ax_velocity.set_title('Velocity Estimation (Alpha-Beta)', fontweight='bold')
ax_velocity.set_ylabel("Velocity (cm/s)")
ax_velocity.grid(True, alpha=0.3)
ax_velocity.axhline(y=0, color='black', linestyle='-', alpha=0.3)

# Risk level
ax_risk = fig.add_subplot(3, 4, 7)
line_risk, = ax_risk.plot([], [], 'r-', lw=3)
ax_risk.set_ylim(-0.5, 3.5)
ax_risk.set_xlim(0, WINDOW)
ax_risk.set_yticks([0, 1, 2, 3])
ax_risk.set_yticklabels(['Safe', 'Caution', 'Warning', 'Critical'])
ax_risk.set_title('Risk Level', fontweight='bold')
ax_risk.grid(True, alpha=0.3)
ax_risk.fill_between([0, WINDOW], 0, 1, color='green', alpha=0.1)
ax_risk.fill_between([0, WINDOW], 1, 2, color='yellow', alpha=0.1)
ax_risk.fill_between([0, WINDOW], 2, 3, color='orange', alpha=0.1)
ax_risk.fill_between([0, WINDOW], 3, 4, color='red', alpha=0.1)

# System mode
ax_mode = fig.add_subplot(3, 4, 8)
line_mode, = ax_mode.plot([], [], 'k-', lw=3)
ax_mode.set_ylim(-0.5, 2.5)
ax_mode.set_xlim(0, WINDOW)
ax_mode.set_yticks([0, 1, 2])
ax_mode.set_yticklabels(['OK', 'Degraded', 'Safe'])
ax_mode.set_title('System Mode', fontweight='bold')
ax_mode.grid(True, alpha=0.3)

# Row 3: Sensor Health and Metrics
ax_health = fig.add_subplot(3, 4, (9, 10))
health_bars = ax_health.barh(labels, [0]*4, color=['green']*4)
ax_health.set_xlim(0, 3)
ax_health.set_xticks([0, 1, 2])
ax_health.set_xticklabels(['OK', 'Suspect', 'Faulty'])
ax_health.set_title('Sensor Health Status', fontweight='bold')
ax_health.set_xlabel('State')
ax_health.grid(True, axis='x', alpha=0.3)

# Timing metrics
ax_timing = fig.add_subplot(3, 4, 11)
line_latency, = ax_timing.plot([], [], 'b-', lw=2)
ax_timing.set_ylim(0, 150)
ax_timing.set_xlim(0, 100)
ax_timing.set_title('End-to-End Latency', fontweight='bold')
ax_timing.set_ylabel("Latency (ms)")
ax_timing.set_xlabel("Samples")
ax_timing.grid(True, alpha=0.3)
ax_timing.axhline(y=150, color='r', linestyle='--', alpha=0.5, label='Target: 150ms')
ax_timing.legend()

# System metrics display
ax_metrics = fig.add_subplot(3, 4, 12)
ax_metrics.axis('off')
metrics_text = ax_metrics.text(0.1, 0.9, '', transform=ax_metrics.transAxes,
                               verticalalignment='top', fontfamily='monospace',
                               fontsize=10)

plt.tight_layout()

# ============================================================================
# DATA PARSING
# ============================================================================

def parse_serial_data():
    """Parse incoming serial data"""
    global current_raw, current_states, current_latency, current_utilization
    global current_dc, task_wcet, task_misses
    
    lines_to_process = []
    
    # Read all available data
    while ser.in_waiting:
        try:
            line = ser.readline().decode(errors='ignore').strip()
            if line:
                lines_to_process.append(line)
        except Exception as e:
            print(f"Serial read error: {e}")
            continue
    
    # Process the most recent data line and any metrics
    for line in lines_to_process:
        if line.startswith('#'):
            # Metrics line
            if 'METRICS:' in line:
                # Parse: # METRICS: Latency_max=45.123ms, DC=95.5%, U=0.345, Mode=OK
                try:
                    parts = line.split(',')
                    for part in parts:
                        if 'Latency_max=' in part:
                            current_latency = float(part.split('=')[1].replace('ms', ''))
                        elif 'DC=' in part:
                            current_dc = float(part.split('=')[1].replace('%', ''))
                        elif 'U=' in part:
                            current_utilization = float(part.split('=')[1])
                except:
                    pass
            elif 'TASK' in line:
                # Parse task metrics
                try:
                    parts = line.split(':')
                    task_name = parts[0].replace('# TASK', '').strip()
                    metrics = parts[1].split(',')
                    for metric in metrics:
                        if 'WCET=' in metric:
                            wcet = float(metric.split('=')[1].replace('ms', ''))
                            task_wcet[task_name] = wcet
                        elif 'Misses=' in metric:
                            misses = int(metric.split('=')[1])
                            task_misses[task_name] = misses
                except:
                    pass
        else:
            # Data line - process only the last one
            if ',' in line:
                try:
                    # Format: FL,FR,ML,MR,S_FL,S_FR,S_ML,S_MR,D_est,V_est,Risk,Mode
                    parts = line.split(',')
                    
                    if len(parts) >= 12:
                        # Raw distances
                        # FIXED: Accept -1 as "no reading" (max range), treat as valid 0
                        for i, name in enumerate(labels):
                            val = float(parts[i])
                            if val == -1:
                                # Sensor is working but no obstacle detected (max range)
                                current_raw[name] = 0
                            elif val >= 0:
                                current_raw[name] = val
                            else:
                                # Truly invalid reading
                                current_raw[name] = 0
                        
                        # States
                        for i, name in enumerate(labels):
                            current_states[name] = int(parts[4 + i])
                        
                        # Distance estimate
                        d_est = float(parts[8])
                        alpha_beta_distance.append(d_est if d_est >= 0 else 0)
                        
                        # Calculate minimum from current valid sensors
                        # FIXED: Only filter based on STATE, not on value being 0
                        valid_vals = [current_raw[n] for n in labels 
                                     if current_states[n] != STATE_FAULTY]
                        min_dist = min(valid_vals) if valid_vals else 0
                        min_distance.append(min_dist)
                        
                        # Velocity
                        v_est = float(parts[9])
                        velocity.append(v_est)
                        
                        # Risk
                        risk.append(int(parts[10]))
                        
                        # Mode
                        mode.append(int(parts[11]))
                        
                except Exception as e:
                    print(f"Parse error: {e}")
                    continue

# ============================================================================
# ANIMATION UPDATE
# ============================================================================

def update_plot(frame):
    """Update all plots"""
    
    # Parse latest data
    parse_serial_data()
    
    # Update raw sensor data
    for name in labels:
        raw_data[name].append(current_raw[name])
        state_data[name].append(current_states[name])
    
    # Update latency history
    latency_history.append(current_latency)
    
    # Update individual sensor plots
    for name, ax in sensor_axes.items():
        data = list(raw_data[name])
        xs = range(len(data))
        sensor_lines[name].set_data(xs, data)
        
        # Color based on state
        state = current_states[name]
        sensor_lines[name].set_color(STATE_COLORS[state])
        
        # Update title with state - FIXED: Show "IDLE" for OK state with 0 reading
        if state == STATE_OK and current_raw[name] == 0:
            state_name = 'IDLE'
            title_color = 'blue'
        elif state == STATE_OK:
            state_name = 'OK'
            title_color = STATE_COLORS[state]
        elif state == STATE_SUSPECT:
            state_name = 'SUSPECT'
            title_color = STATE_COLORS[state]
        else:  # STATE_FAULTY
            state_name = 'FAULTY'
            title_color = STATE_COLORS[state]
            
        ax.set_title(f"{name} Sensor [{state_name}]", fontweight='bold',
                    color=title_color)
    
    # Update fusion plot
    xs = range(len(min_distance))
    line_min.set_data(xs, list(min_distance))
    line_ab.set_data(xs, list(alpha_beta_distance))
    
    # Update velocity plot
    line_vel.set_data(xs, list(velocity))
    
    # Update risk plot
    line_risk.set_data(xs, list(risk))
    
    # Update mode plot
    line_mode.set_data(xs, list(mode))
    current_mode = mode[-1]
    line_mode.set_color(MODE_COLORS.get(current_mode, 'black'))
    
    # Update health bars
    for i, name in enumerate(labels):
        state = current_states[name]
        health_bars[i].set_width(state)
        health_bars[i].set_color(STATE_COLORS[state])
    
    # Update latency plot
    lat_xs = range(len(latency_history))
    line_latency.set_data(lat_xs, list(latency_history))
    ax_timing.set_xlim(0, max(100, len(latency_history)))
    
    # Update metrics text
    healthy_sensors = sum(1 for s in current_states.values() if s != STATE_FAULTY)
    idle_sensors = sum(1 for n in labels if current_states[n] == STATE_OK and current_raw[n] == 0)
    mode_name = ['OK', 'DEGRADED', 'SAFE'][mode[-1]]
    
    metrics_str = f"""SYSTEM METRICS
──────────────────────
Latency:    {current_latency:.2f} ms
Target:     150.00 ms
Status:     {'✓ PASS' if current_latency < 150 else '✗ FAIL'}

Utilization: {current_utilization:.3f}
RM Bound:    ~0.756
Status:      {'✓ PASS' if current_utilization < 0.756 else '✗ FAIL'}

Diagnostic:  {current_dc:.1f}%
Target:      ≥90.0%
Status:      {'✓ PASS' if current_dc >= 90 else '○ N/A'}

Sensors:     {healthy_sensors}/4 OK
Idle:        {idle_sensors}/4 (no obstacles)
Mode:        {mode_name}
──────────────────────
"""
    
    # Add task WCET info if available
    if task_wcet:
        metrics_str += "\nTASK WCET (ms):\n"
        for task, wcet in sorted(task_wcet.items()):
            misses = task_misses.get(task, 0)
            metrics_str += f"  {task[:12]:<12} {wcet:>6.2f}"
            if misses > 0:
                metrics_str += f" ⚠ {misses}"
            metrics_str += "\n"
    
    metrics_text.set_text(metrics_str)
    
    return (list(sensor_lines.values()) + [line_min, line_ab, line_vel, 
            line_risk, line_mode, line_latency])

# ============================================================================
# MAIN ANIMATION
# ============================================================================

print("Starting Real-Time Obstacle Detection Visualization...")
print(f"Connected to: {PORT}")
print("4x Ultrasonic Sensors (FL, FR, ML, MR)")
print("Press Ctrl+C to exit")
print("")

ani = FuncAnimation(fig, update_plot, interval=UPDATE_INTERVAL_MS, 
                   blit=False, cache_frame_data=False)

try:
    plt.show()
except KeyboardInterrupt:
    print("\nShutting down...")
finally:
    ser.close()
    print("Serial port closed.")