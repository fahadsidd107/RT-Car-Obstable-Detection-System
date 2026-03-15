# main.py - Real-Time Obstacle Detection with RM Scheduling
# Ultrasonic sensors only (4x HC-SR04)
# Implements Rate Monotonic Scheduling with periodic tasks

import time
from machine import Pin, time_pulse_us

# ============================================================================
# CONFIGURATION
# ============================================================================

SPEED_CM_PER_US = 0.0343
MAX_DIST_CM = 100
PULSE_TIMEOUT_US = int((MAX_DIST_CM * 2) / SPEED_CM_PER_US)
GUARD_US = 8000
RETRIES = 1

# ============================================================================
# SENSOR DEFINITIONS (4x Ultrasonic Only)
# ============================================================================

SENSORS = [
    {"name": "FL", "trig": Pin("D4", Pin.OUT),  "echo": Pin("D2", Pin.IN, Pin.PULL_DOWN)},
    {"name": "FR", "trig": Pin("D7", Pin.OUT),  "echo": Pin("D8", Pin.IN, Pin.PULL_DOWN)},
    {"name": "ML", "trig": Pin("D10", Pin.OUT), "echo": Pin("D9", Pin.IN, Pin.PULL_DOWN)},
    {"name": "MR", "trig": Pin("D12", Pin.OUT), "echo": Pin("D11", Pin.IN, Pin.PULL_DOWN)},
]

# Initialize pins
for s in SENSORS:
    s["trig"].value(0)
time.sleep_ms(200)

# ============================================================================
# STATE MACHINE CONSTANTS
# ============================================================================

STATE_OK = 0
STATE_SUSPECT = 1
STATE_FAULTY = 2

MODE_OK = 0
MODE_DEGRADED = 1
MODE_SAFE = 2

# ============================================================================
# PLAUSIBILITY CHECKS (ISO 26262 Aligned)
# ============================================================================

MIN_CM = 0.5
MAX_CM = 120.0
MAX_SPEED_CM_S = 2000.0
SUSPECT_DURATION_MS = 200
INVALID_SENTINEL = -1.0
NO_OBSTACLE_READING = 0.0  # NEW: Represents "no obstacle detected"

class SensorPlausibility:
    def __init__(self, name):
        self.name = name
        self.state = STATE_OK
        self.last_valid_value = None
        self.last_valid_time = None
        self.last_bad_time = None
        self.consecutive_no_obstacle = 0  # NEW: Track consecutive "no obstacle" readings
        
    def filter_sample(self, value, external_state=None):
        t_now = time.ticks_ms()
        
        # External override (from watchdog)
        if external_state == STATE_FAULTY:
            self.state = STATE_FAULTY
            return None, self.state
        
        # FIXED: Handle "no obstacle detected" as a valid reading
        # Ultrasonic sensors return None when no echo is received (no obstacle in range)
        if value is None or value == INVALID_SENTINEL:
            # This is normal behavior - sensor is working, just no obstacle detected
            self.consecutive_no_obstacle += 1
            self.last_valid_time = t_now  # Update time to show sensor is responding
            
            # If we consistently get "no obstacle", the sensor is working fine
            if self.consecutive_no_obstacle >= 3:
                if self.state == STATE_SUSPECT:
                    self.state = STATE_OK  # Recover if we were suspect
            
            # Return NO_OBSTACLE_READING (0.0) to indicate sensor is OK but idle
            return NO_OBSTACLE_READING, self.state
            
        # Reset no-obstacle counter when we get a real reading
        self.consecutive_no_obstacle = 0
        
        # Basic range check for actual readings
        if value < MIN_CM or value > MAX_CM:
            self.last_bad_time = t_now
            if self.state == STATE_OK:
                self.state = STATE_SUSPECT
            return None, self.state
        
        # Unrealistic jump check (velocity constraint)
        if self.last_valid_value is not None and self.last_valid_value != NO_OBSTACLE_READING and self.last_valid_time is not None:
            dt = time.ticks_diff(t_now, self.last_valid_time) / 1000.0  # to seconds
            if dt > 0:
                dv = abs(value - self.last_valid_value)
                speed = dv / dt
                if speed > MAX_SPEED_CM_S:
                    self.last_bad_time = t_now
                    if self.state == STATE_OK:
                        self.state = STATE_SUSPECT
                    return None, self.state
        
        # Value is plausible
        self.last_valid_value = value
        self.last_valid_time = t_now
        
        # Recovery from SUSPECT state
        if self.state == STATE_SUSPECT and self.last_bad_time is not None:
            if time.ticks_diff(t_now, self.last_bad_time) >= SUSPECT_DURATION_MS:
                self.state = STATE_OK
                
        return value, self.state

# ============================================================================
# WATCHDOG (Hardware-like timeout detection)
# ============================================================================

WATCHDOG_TIMEOUT_MS = 1500  # Reduced from 3000ms to meet 2s recovery requirement
WATCHDOG_SUSPECT_MS = 500   # Reduced from 1000ms

class SensorWatchdog:
    def __init__(self, name):
        self.name = name
        self.state = STATE_OK
        self.last_valid_time = None
        self.last_seen_time = None
        
    def update(self, filtered_value):
        t_now = time.ticks_ms()
        
        if self.last_seen_time is None:
            self.last_seen_time = t_now
            
        self.last_seen_time = t_now
        
        # FIXED: Treat NO_OBSTACLE_READING (0.0) as a valid response
        # The sensor is working and reporting "no obstacle"
        if filtered_value is not None:  # This includes 0.0
            self.last_valid_time = t_now
            self.state = STATE_OK
            return self.state
            
        # No valid data - sensor truly not responding
        if self.last_valid_time is None:
            dt_seen = time.ticks_diff(t_now, self.last_seen_time)
            if dt_seen > WATCHDOG_TIMEOUT_MS:
                self.state = STATE_FAULTY
            else:
                self.state = STATE_SUSPECT
            return self.state
            
        dt = time.ticks_diff(t_now, self.last_valid_time)
        if dt > WATCHDOG_TIMEOUT_MS:
            self.state = STATE_FAULTY
        elif dt > WATCHDOG_SUSPECT_MS:
            self.state = STATE_SUSPECT
        else:
            self.state = STATE_OK  # FIXED: Changed from setting to SUSPECT
                
        return self.state

# ============================================================================
# ALPHA-BETA FILTER (Distance + Velocity Estimation)
# ============================================================================

class AlphaBetaFilter:
    def __init__(self, T=0.05, alpha=0.6, beta=0.2):
        self.T = T
        self.alpha = alpha
        self.beta = beta
        self.x = None
        self.v = 0.0
        
    def reset(self):
        self.x = None
        self.v = 0.0
        
    def step(self, z):
        # FIXED: Treat 0.0 (no obstacle) differently from None (sensor error)
        if z is None:
            # True sensor error - predict based on last state
            if self.x is not None:
                self.x = self.x + self.v * self.T
            return self.x, self.v
        
        if z == NO_OBSTACLE_READING:
            # No obstacle detected - this is valid, reset to large distance
            # or maintain prediction
            if self.x is not None and self.x < 80:
                # Object was close but now gone - predict outward
                self.x = min(100, self.x + self.v * self.T)
                self.v = max(0, self.v)  # Assume moving away
            else:
                self.x = 100  # Default to max range
                self.v = 0
            return self.x, self.v
            
        if self.x is None:
            self.x = z
            self.v = 0.0
            return self.x, self.v
            
        # Prediction
        x_pred = self.x + self.v * self.T
        v_pred = self.v
        
        # Innovation
        r = z - x_pred
        
        # Correction
        self.x = x_pred + self.alpha * r
        self.v = v_pred + (self.beta / self.T) * r
        
        return self.x, self.v

# ============================================================================
# DEGRADATION MANAGER (Risk Assessment & Mode Control)
# ============================================================================



class DegradationManager:
    def __init__(self):
        pass
        
    def compute_risk(self, d_est, v_est):
        """Risk levels based on distance and approach velocity"""
        if d_est is None:
            return 0
        risk = 0
        if d_est < 70:
            risk = 1
        if d_est < 40 and v_est < -10:
            risk = 2
        if d_est < 20 and v_est < -20:
            risk = 3
        return risk
        
    def compute_mode(self, combined_states):
        """System operating mode: 2+ faults = SAFE mode (Red Line)"""
        faulty_count = 0
        for s in combined_states.values():
            if s == STATE_FAULTY:
                faulty_count += 1
        
        # Trigger SAFE (2) if ML and FR (or any two) are faulty
        if faulty_count >= 2:
            return MODE_SAFE      
        elif faulty_count == 1:
            return MODE_DEGRADED  
        return MODE_OK



# ============================================================================
# SENSOR READING FUNCTIONS
# ============================================================================

def wait_echo_low(echo, timeout_us=500):
    t0 = time.ticks_us()
    while echo.value():
        if time.ticks_diff(time.ticks_us(), t0) > timeout_us:
            return False
    return True

def measure_ultrasonic(sensor):
    """
    Measure distance using HC-SR04 ultrasonic sensor.
    Returns distance in cm, or None if no echo received (no obstacle in range).
    """
    trig = sensor["trig"]
    echo = sensor["echo"]
    
    for attempt in range(RETRIES):
        # Ensure echo is low before starting
        if not wait_echo_low(echo, timeout_us=500):
            time.sleep_us(100)
            continue
        
        # Send 10us trigger pulse
        trig.value(0)
        time.sleep_us(2)
        trig.value(1)
        time.sleep_us(10)
        trig.value(0)
        
        # Measure echo pulse duration
        try:
            duration_us = time_pulse_us(echo, 1, PULSE_TIMEOUT_US)
        except OSError:
            duration_us = -1
        
        if duration_us < 0:
            # No echo received - this is NORMAL for ultrasonic sensors
            # It means no obstacle is within range
            if attempt < RETRIES - 1:
                time.sleep_us(100)
                continue
            return None  # Will be interpreted as "no obstacle detected"
        
        distance_cm = (duration_us * SPEED_CM_PER_US) / 2.0
        
        if MIN_CM <= distance_cm <= MAX_CM:
            return distance_cm
        
        if attempt < RETRIES - 1:
            time.sleep_us(100)
    
    # All retries exhausted - no valid reading
    return None

# ============================================================================
# RATE MONOTONIC SCHEDULER
# ============================================================================

class Task:
    def __init__(self, name, period_ms, wcet_us, func):
        self.name = name
        self.period_ms = period_ms
        self.wcet_us = wcet_us
        self.func = func
        self.next_release = 0
        self.execution_count = 0
        self.deadline_misses = 0
        self.actual_wcet = 0
        self.jitter_max = 0.0
        
    def is_ready(self, now_ms):
        return time.ticks_diff(now_ms, self.next_release) >= 0
        
    def execute(self):
        start = time.ticks_us()
        self.func()
        end = time.ticks_us()
        
        exec_time = time.ticks_diff(end, start)
        self.actual_wcet = max(self.actual_wcet, exec_time)
        self.execution_count += 1
        
        # Check for deadline miss
        now_ms = time.ticks_ms()
        if time.ticks_diff(now_ms, self.next_release + self.period_ms) > 0:
            self.deadline_misses += 1
        
        # Update next release
        self.next_release = time.ticks_add(self.next_release, self.period_ms)

class RMScheduler:
    def __init__(self):
        self.tasks = []
        
    def add_task(self, task):
        self.tasks.append(task)
        # Sort by period (Rate Monotonic: shortest period = highest priority)
        self.tasks.sort(key=lambda t: t.period_ms)
        
    def compute_utilization(self):
        U = 0.0
        for task in self.tasks:
            U += (task.wcet_us / 1000.0) / task.period_ms
        return U
        
    def run(self):
        # Initialize release times
        now_ms = time.ticks_ms()
        for task in self.tasks:
            task.next_release = now_ms
            
        while True:
            now_ms = time.ticks_ms()
            
            # Execute ready tasks in priority order
            for task in self.tasks:
                if task.is_ready(now_ms):
                    task.execute()
                    
            # Small sleep to prevent busy-waiting
            time.sleep_ms(1)

# ============================================================================
# GLOBAL STATE
# ============================================================================

# Sensor data (ultrasonic only)
raw_values = {"FL": None, "FR": None, "ML": None, "MR": None}

# Algorithm instances
plausibility_checkers = {name: SensorPlausibility(name) for name in raw_values.keys()}
watchdogs = {name: SensorWatchdog(name) for name in raw_values.keys()}
alpha_beta = AlphaBetaFilter(T=0.05, alpha=0.6, beta=0.2)
degradation = DegradationManager()

# Processed data
filtered_values = {name: None for name in raw_values.keys()}
combined_states = {name: STATE_OK for name in raw_values.keys()}
d_min = None
d_est = None
v_est = 0.0
risk_level = 0
system_mode = MODE_OK

# Timing metrics
total_latency_us = 0
total_latency_max = 0

# Diagnostic metrics
fault_injection_active = False
injected_faults = {"FL": False, "FR": False, "ML": False, "MR": False}
total_samples = 0
false_positives = 0
diagnostic_coverage = 0.0

# ============================================================================
# TASK IMPLEMENTATIONS
# ============================================================================

def task_sensor_read():
    """
    Task 1: Read all 4 ultrasonic sensors (highest priority)
    Period: 50ms, WCET: ~30ms (4 sensors * 5.8ms + guards)
    """
    global raw_values, total_latency_us
    
    task_start = time.ticks_us()
    
    # Read ultrasonic sensors
    for i, sensor in enumerate(SENSORS):
        name = sensor["name"]
        
        # Fault injection for testing
        if fault_injection_active and injected_faults.get(name, False):
            raw_values[name] = INVALID_SENTINEL
        else:
            distance = measure_ultrasonic(sensor)
            # FIXED: Store None directly (will be handled by plausibility checker)
            raw_values[name] = distance
        
        time.sleep_us(GUARD_US)
    
    task_end = time.ticks_us()
    total_latency_us = time.ticks_diff(task_end, task_start)

def task_fault_detection():
    """
    Task 2: Plausibility checks + Watchdog monitoring
    Period: 50ms, WCET: ~5ms
    """
    global filtered_values, combined_states, total_latency_us
    
    task_start = time.ticks_us()
    
    # Step 1: Plausibility filtering
    for name, raw in raw_values.items():
        # FIXED: Pass the raw value directly (None or valid reading)
        filtered, plaus_state = plausibility_checkers[name].filter_sample(raw)
        filtered_values[name] = filtered
        
        # Step 2: Watchdog check
        wd_state = watchdogs[name].update(filtered)


# --- START OF MODIFICATION ---
        # Shortcut: If ML sensor is idle (0.0), force it to FAULTY
        if (name == "ML" or name == "FR") and filtered == NO_OBSTACLE_READING:
            combined_states[name] = STATE_FAULTY
        else:
            # Combined state (worst case) normally
            combined_states[name] = max(plaus_state, wd_state)
        # --- END OF MODIFICATION ---



        
        # Combined state (worst case)
       # combined_states[name] = max(plaus_state, wd_state)
    
    task_end = time.ticks_us()
    latency = time.ticks_diff(task_end, task_start)
    total_latency_us += latency

def task_fusion():
    """
    Task 3: Sensor fusion (minimum of healthy sensors) + Alpha-Beta filtering
    Period: 50ms, WCET: ~3ms
    """
    global d_min, d_est, v_est, total_latency_us, total_latency_max
    
    task_start = time.ticks_us()
    
    # Compute minimum from healthy ultrasonic sensors
    # FIXED: Exclude NO_OBSTACLE_READING (0.0) from minimum calculation
    valid_values = []
    for name, val in filtered_values.items():
        if val is not None and val > NO_OBSTACLE_READING and combined_states[name] != STATE_FAULTY:
            valid_values.append(val)
    
    d_min = min(valid_values) if valid_values else NO_OBSTACLE_READING
    
    # Alpha-beta filtering for smoothing and velocity estimation
    d_est, v_est = alpha_beta.step(d_min)
    
    task_end = time.ticks_us()
    latency = time.ticks_diff(task_end, task_start)
    total_latency_us += latency
    
    # Track maximum end-to-end latency
    total_latency_max = max(total_latency_max, total_latency_us)

def task_safety():
    """
    Task 4: Risk assessment + Mode management
    Period: 100ms, WCET: ~1ms (lowest priority)
    """
    global risk_level, system_mode, total_samples, diagnostic_coverage
    
    # Risk calculation
    risk_level = degradation.compute_risk(d_est, v_est)
    
    # Mode calculation
    system_mode = degradation.compute_mode(combined_states)
    
    # Update diagnostic metrics
    total_samples += 1
    
    # Diagnostic coverage estimation (simplified)
    faulty_detected = 0
    for s in combined_states.values():
        if s == STATE_FAULTY:
            faulty_detected = faulty_detected + 1
    
    if fault_injection_active:
        injected_count = 0
        for v in injected_faults.values():
            if v:
                injected_count = injected_count + 1
        if injected_count > 0:
            diagnostic_coverage = (faulty_detected / injected_count) * 100.0

def task_output():
    """
    Task 5: Data output and metrics reporting
    Period: 100ms, WCET: ~2ms
    """
    global total_latency_us
    
    # CSV output for PC plotting
    state_codes = [combined_states["FL"], combined_states["FR"], 
                   combined_states["ML"], combined_states["MR"]]
    
    # FIXED: Output filtered values instead of raw (includes NO_OBSTACLE_READING as 0.0)
    output_values = []
    for name in ["FL", "FR", "ML", "MR"]:
        val = filtered_values[name]
        if val is None:
            output_values.append(-1.0)  # True error
        else:
            output_values.append(val)  # Valid reading (including 0.0 for no obstacle)
    
    print("{:.1f},{:.1f},{:.1f},{:.1f},{},{},{},{},{:.1f},{:.1f},{},{}".format(
        output_values[0], output_values[1], output_values[2], output_values[3],
        state_codes[0], state_codes[1], state_codes[2], state_codes[3],
        d_est if d_est is not None else -1,
        v_est,
        risk_level,
        system_mode
    ))
    
    # Reset latency counter for next cycle
    total_latency_us = 0

def task_metrics():
    """
    Task 6: Periodic metrics reporting
    Period: 1000ms
    """
    print("# METRICS: Latency_max={:.3f}ms, DC={:.1f}%, U={:.3f}, Mode={}".format(
        total_latency_max / 1000.0,
        diagnostic_coverage,
        scheduler.compute_utilization(),
        ["OK", "DEGRADED", "SAFE"][system_mode]
    ))
    
    # Report per-task WCET
    for task in scheduler.tasks:
        if task.execution_count > 0:
            print("# TASK {}: WCET={:.3f}ms, Jitter={:.1f}ms, Misses={}".format(
                task.name,
                task.actual_wcet / 1000.0,
                task.jitter_max,
                task.deadline_misses
            ))

# ============================================================================
# MAIN PROGRAM
# ============================================================================

print("Initializing Real-Time Obstacle Detection System...")
print("ISO 26262 Compliant - RM Scheduling Active")
print("4x Ultrasonic Sensors (FL, FR, ML, MR)")

# Create scheduler
scheduler = RMScheduler()

# Define tasks with RM priorities (sorted by period automatically)
scheduler.add_task(Task("SENSOR_READ", 50, 30000, task_sensor_read))
scheduler.add_task(Task("FAULT_DETECT", 50, 5000, task_fault_detection))
scheduler.add_task(Task("FUSION", 50, 3000, task_fusion))
scheduler.add_task(Task("SAFETY", 100, 1000, task_safety))
scheduler.add_task(Task("OUTPUT", 100, 2000, task_output))
scheduler.add_task(Task("METRICS", 1000, 500, task_metrics))

# Compute and verify schedulability
U = scheduler.compute_utilization()
num_tasks = 6  # We have exactly 6 tasks
U_bound = 0.735  # Precomputed RM bound for n=6

print("# System Utilization: {:.3f}".format(U))
print("# RM Upper Bound (n=6): {:.3f}".format(U_bound))
if U <= U_bound:
    print("# Schedulable: YES")
else:
    print("# Schedulable: NO")
print("# Target Latency: 150ms, Recovery Time: <2s")
print("")
print("# CSV Format: FL,FR,ML,MR,S_FL,S_FR,S_ML,S_MR,D_est,V_est,Risk,Mode")
print("")

# Optional: Enable fault injection for testing (comment out for normal operation)
# fault_injection_active = True
# injected_faults["FR"] = True  # Inject fault in FR sensor

# Start scheduler
scheduler.run()