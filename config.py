import os

# 1. Simulation parameters (aligned with Lab 4)
TIME_STEP = 32                  # Webots time step in ms
MAX_WHEEL_SPEED = 3.0           # Maximum wheel velocity in rad/s
MAX_STEPS = 1875                # Trial step limit (60s / 0.032s)

# 2. Sensor thresholds (calibrated in Webots, raw IR values)
COLLISION_THRESHOLD = 1000.0    # Proximity value indicating wall collision
BLACK_MARKER_THRESHOLD = 550.0  # Ground value threshold (white ~850, black ~300)

# 3. Reward zone bounds (Webots NUE coordinates: horizontal plane is X-Z)
REWARD_Z_MAX = -0.10            # Upper corridor Z boundary
REWARD_A_X_MAX = -0.30          # Left reward zone (T-Maze A: x <= -0.30)
REWARD_B_X_MIN = 0.30           # Right reward zone (T-Maze B: x >= 0.30)

# 4. Robustness perturbation settings (Task 4)
PERTURBATION_ENABLED = False    # False: clean baseline; True: add Gaussian noise
PROX_NOISE_STD = 15.0           # Noise std for proximity sensors
GROUND_NOISE_STD = 20.0         # Noise std for ground sensors

# 5. Reproducibility and relative paths
RANDOM_SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
