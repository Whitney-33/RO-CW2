"""Supervisor for the evolved (ER) T-maze controller (Task 2, Member 2).

Modes (keyboard in the 3D window, or the ER_MODE environment variable for batch runs):
    S / evolve    run the genetic algorithm and save the champion to Best.npy
    R / demo      run Best.npy once in T-maze A and once in T-maze B
    E / evaluate  run Best.npy for EVAL_TRIALS_PER_MAZE trials per maze, write
                  eval_logger CSVs (results/er_*.csv) and a per-trial summary
    L / lesion    as evaluate, but the recurrent memory of the network is cleared
                  every step (analysis only, not a competing controller)

Every trial (training or evaluation) starts from the same state: the robot is
stopped, the black mark is placed for the requested maze (hidden below the
floor for maze A, flush with the floor for maze B), the e-puck is put back at
the Lab 4 start pose, physics is reset, the simulation settles for
SETTLE_STEPS steps, and the robot controller clears its network state when it
receives the genotype.  A trial ends when the robot centre enters a reward zone
or after config.MAX_STEPS control steps.  During evolution only, trials of
robots that are stuck or no longer making progress are cut short.

The supervisor reads the true robot position (Supervisor API) to score fitness
and log trajectories.  The robot itself only uses its ground and proximity
sensors (no GPS).

Credits: structure (emitter/receiver protocol, pose reset, fitness display)
adapted from the F20/21RO Lab 4 supervisorGA controller.  Drafted with the help
of a generative AI coding assistant; reviewed and tested by the group.
"""

import csv
import json
import os
import platform
import random
import sys
import time

import numpy as np
from controller import Keyboard, Supervisor

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config  # noqa: E402
from eval_logger import EvalLogger  # noqa: E402
import er_fitness as fit  # noqa: E402
import ga  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BEST_GENOTYPE_FILE = os.path.join(HERE, "Best.npy")
ER_RESULTS_DIR = os.path.join(config.RESULTS_DIR, "er")

# ------------------------------------------------------------------ evolution settings
POPULATION_SIZE = int(os.environ.get("ER_POPULATION", 40))
MAX_GENERATIONS = int(os.environ.get("ER_GENERATIONS", 100))
NUM_ELITE = 2
TRIALS_PER_MAZE = 2               # trials per maze for every genotype in every generation
# Early stop: the generation best has solved all its trials for SOLVED_STREAK_MIN generations
# in a row AND the best fitness has not improved by IMPROVEMENT_EPS for PLATEAU_GENERATIONS.
SOLVED_STREAK_MIN = 10
PLATEAU_GENERATIONS = 15
IMPROVEMENT_EPS = 0.01
VALIDATION_CANDIDATES = 5         # final population members re-tested before choosing Best.npy
VALIDATION_HISTORY = 10           # ... plus the best genotypes of the last generations
VALIDATION_TRIALS_PER_MAZE = 5
EVOLUTION_SEED = config.RANDOM_SEED

# ------------------------------------------------------------------ evaluation settings
EVAL_TRIALS_PER_MAZE = int(os.environ.get("ER_EVAL_TRIALS", 10))
TRACE_TRIALS = 3                  # trials per maze for which hidden-state traces are saved

# ------------------------------------------------------------------ arena (Lab 4 values)
START_TRANSLATION = [0.007, 0.0, 0.35]
START_ROTATION = [-0.5, 0.5, 0.5, 2.09]
MARK_TRANSLATION = {fit.MAZE_A: [0.01, -0.1, 0.193],      # hidden below the floor
                    fit.MAZE_B: [0.01, -0.0249, 0.193]}   # top flush with the floor
SETTLE_STEPS = 10
MAZES = (fit.MAZE_A, fit.MAZE_B)
ROBOT_SILENCE_LIMIT = 100         # steps without telemetry before a trial is aborted


class SimulationEnded(Exception):
    """Raised when Webots stops the simulation (step returns -1)."""


def noise_tag():
    return "noisy" if config.PERTURBATION_ENABLED else "clean"


class SupervisorER:
    def __init__(self):
        self.supervisor = Supervisor()
        self.time_step = config.TIME_STEP

        self.robot_node = self._get_node("Controller")
        self.trans_field = self.robot_node.getField("translation")
        self.rot_field = self.robot_node.getField("rotation")
        self.mark_node = self._get_node("Mark")
        self.mark_field = self.mark_node.getField("translation")

        self.emitter = self.supervisor.getDevice("emitter")
        self.receiver = self.supervisor.getDevice("receiver")
        self.receiver.enable(self.time_step)

        self.display = self.supervisor.getDevice("display")
        self.prev_plot = None
        if self.display:
            self.display.drawText("Fitness (Best - Red)", 0, 0)
            self.display.drawText("Fitness (Average - Green)", 0, 10)

        self.genome_length = 0
        self.hidden_size = 0
        self.trial_counter = 0
        self.sim_steps = 0

    def _get_node(self, def_name):
        node = self.supervisor.getFromDef(def_name)
        if node is None:
            sys.stderr.write(f"No DEF {def_name} node found in the current world file\n")
            sys.exit(1)
        return node

    # ------------------------------------------------------------------ simulation helpers
    def step(self):
        if self.supervisor.step(self.time_step) == -1:
            raise SimulationEnded()
        self.sim_steps += 1

    def time_ms(self):
        return int(round(self.supervisor.getTime() * 1000))

    def read_packets(self):
        """Return telemetry packets (split text) and record the genome length announcements."""
        packets = []
        while self.receiver.getQueueLength() > 0:
            fields = self.receiver.getString().split()
            self.receiver.nextPacket()
            if not fields:
                continue
            if fields[0] == "H":
                self.genome_length, self.hidden_size = int(fields[1]), int(fields[2])
            elif fields[0] == "S":
                packets.append(fields)
        return packets

    def wait_for_robot(self, max_steps=300):
        """Wait until the e-puck controller has announced its genome length."""
        for _ in range(max_steps):
            if self.genome_length > 0:
                return True
            self.step()
            self.read_packets()
        print("ERROR: no message from the e-puck. Is its controller set to 'epuck_python - ER'?", flush=True)
        return False

    def stop_robot(self):
        self.emitter.send("X")

    def load_best_genotype(self):
        if not os.path.exists(BEST_GENOTYPE_FILE):
            print(f"ERROR: {BEST_GENOTYPE_FILE} not found. Run the evolution first.", flush=True)
            return None
        genotype = np.load(BEST_GENOTYPE_FILE)
        if len(genotype) != self.genome_length:
            print(f"ERROR: Best.npy has {len(genotype)} genes but the network needs "
                  f"{self.genome_length}.", flush=True)
            return None
        return genotype

    # ------------------------------------------------------------------ one trial
    def prepare_trial(self, maze):
        """Stop the robot, set the maze, reset the robot pose and let physics settle."""
        self.stop_robot()
        self.step()
        self.step()
        self.mark_field.setSFVec3f(MARK_TRANSLATION[maze])
        self.mark_node.resetPhysics()
        self.trans_field.setSFVec3f(START_TRANSLATION)
        self.rot_field.setSFRotation(START_ROTATION)
        self.robot_node.resetPhysics()
        for _ in range(SETTLE_STEPS):
            self.step()
        self.read_packets()   # discard anything sent before the trial

    def run_trial(self, genotype, maze, seed, training, lesion=False, logger=None, trace=None):
        """Run one trial and return its summary dictionary (including fitness)."""
        self.trial_counter += 1
        trial_id = self.trial_counter
        self.prepare_trial(maze)
        genes = " ".join(repr(float(gene)) for gene in genotype)
        self.emitter.send(f"T {trial_id} {seed} {int(lesion)} {genes}")

        recorder = fit.TrialRecorder(maze)
        positions = {}
        compute_us = []
        silent_steps = 0
        while not recorder.finished():
            self.step()
            x, _, z = self.robot_node.getPosition()
            positions[self.time_ms()] = (x, z)
            packets = [p for p in self.read_packets() if int(p[1]) == trial_id]
            silent_steps = 0 if packets else silent_steps + 1
            if silent_steps > ROBOT_SILENCE_LIMIT:
                raise RuntimeError("the e-puck controller stopped sending telemetry")
            for packet in packets:
                self._record_step(packet, positions, recorder, compute_us, logger, trace)
                if recorder.finished():
                    break
            if training and (recorder.stuck() or recorder.stagnating()):
                break
        self.stop_robot()

        summary = recorder.summary()
        summary.update({"seed": seed, "lesion": int(lesion),
                        "mean_compute_us": round(float(np.mean(compute_us)), 2) if compute_us else 0.0})
        summary["fitness"] = round(fit.trial_fitness(summary), 5)
        return summary

    @staticmethod
    def _record_step(packet, positions, recorder, compute_us, logger, trace):
        """Unpack one telemetry packet and pass it to the recorder / loggers."""
        step_index, time_ms = int(packet[2]), int(packet[3])
        values = [float(v) for v in packet[4:]]
        ground, prox = values[0:3], values[3:11]
        v_l, v_r, step_compute_us = values[11:14]
        hidden = values[14:]
        # Position at the same simulation time as the sensor reading.
        if time_ms in positions:
            x, z = positions.pop(time_ms)
        else:
            x, z = positions[max(positions)]
        recorder.add_step(x, z, prox, v_l, v_r)
        compute_us.append(step_compute_us)
        if logger is not None:
            logger.log_step(step_index, ground, prox, v_l, v_r, x=x, y=z)
        if trace is not None:
            trace.writerow([step_index, time_ms / 1000.0, round(x, 5), round(z, 5),
                            *ground, *prox, v_l, v_r, *hidden])

    # ------------------------------------------------------------------ evolution
    def evaluate_genotype(self, genotype, seed_base):
        """Fitness = mean trial fitness over TRIALS_PER_MAZE trials in each maze."""
        summaries = []
        for repeat in range(TRIALS_PER_MAZE):
            for maze_index, maze in enumerate(MAZES):
                seed = seed_base + 2 * repeat + maze_index
                summaries.append(self.run_trial(genotype, maze, seed, training=True))
        return float(np.mean([s["fitness"] for s in summaries])), summaries

    def run_evolution(self):
        if not self.wait_for_robot():
            return
        random.seed(EVOLUTION_SEED)
        np.random.seed(EVOLUTION_SEED)
        os.makedirs(ER_RESULTS_DIR, exist_ok=True)
        print(f">>> Evolution: population {POPULATION_SIZE}, max {MAX_GENERATIONS} generations, "
              f"{self.genome_length} genes, seed {EVOLUTION_SEED}", flush=True)

        start_wall, start_steps, start_trials = time.time(), self.sim_steps, self.trial_counter
        population = ga.create_random_population(POPULATION_SIZE, self.genome_length)
        best_per_generation = []
        solved_streak = 0
        best_so_far, last_improvement = -np.inf, 0
        stop_reason = "max_generations"
        log_path = os.path.join(ER_RESULTS_DIR, "evolution_log.csv")
        pop_path = os.path.join(ER_RESULTS_DIR, "evolution_population.csv")
        with open(log_path, "w", newline="") as log_file, open(pop_path, "w", newline="") as pop_file:
            log = csv.writer(log_file)
            log.writerow(["generation", "best_fitness", "mean_fitness", "std_fitness", "median_fitness",
                          "min_fitness", "best_success_A", "best_success_B", "pop_success_rate_A",
                          "pop_success_rate_B", "pop_both_solved_rate", "pop_wrong_turn_rate",
                          "wall_time_s", "sim_steps", "trials"])
            pop_log = csv.writer(pop_file)
            pop_log.writerow(["generation", "individual", "fitness",
                              "success_rate_A", "fitness_A", "outcome_A", "steps_A",
                              "success_rate_B", "fitness_B", "outcome_B", "steps_B"])

            for generation in range(MAX_GENERATIONS):
                scored, details = [], []
                for index, genotype in enumerate(population):
                    seed_base = EVOLUTION_SEED * 100000 + generation * 1000 + index * 2 * TRIALS_PER_MAZE
                    fitness, summaries = self.evaluate_genotype(genotype, seed_base)
                    scored.append((genotype, fitness))
                    details.append(summaries)
                    pop_log.writerow([generation, index, round(fitness, 5),
                                      *self._maze_columns(summaries, fit.MAZE_A),
                                      *self._maze_columns(summaries, fit.MAZE_B)])

                best_index = int(np.argmax([f for _, f in scored]))
                best_genotype, best_fitness = scored[best_index]
                stats = self._generation_stats(scored, details, best_index)
                log.writerow([generation, *stats, round(time.time() - start_wall, 1),
                              self.sim_steps - start_steps, self.trial_counter - start_trials])
                log_file.flush()
                pop_file.flush()
                print(f"Gen {generation:3d}  best {best_fitness:6.3f}  mean {stats[1]:6.3f}  "
                      f"best solves A/B: {stats[5]}/{stats[6]}  pop success A {stats[7]:.2f} "
                      f"B {stats[8]:.2f}  both {stats[9]:.2f}", flush=True)

                best_per_generation.append(np.array(best_genotype))
                np.save(os.path.join(ER_RESULTS_DIR, "best_genotype_per_generation.npy"),
                        np.array(best_per_generation))
                np.save(BEST_GENOTYPE_FILE, best_genotype)    # provisional; replaced after validation
                self.plot_fitness(generation, best_fitness, stats[1])

                solved = all(s["success"] for s in details[best_index])
                solved_streak = solved_streak + 1 if solved else 0
                if best_fitness > best_so_far + IMPROVEMENT_EPS:
                    best_so_far, last_improvement = best_fitness, generation
                if solved_streak >= SOLVED_STREAK_MIN and generation - last_improvement >= PLATEAU_GENERATIONS:
                    stop_reason = (f"solved for {solved_streak} generations and no improvement "
                                   f"for {generation - last_improvement} generations")
                    break
                if generation < MAX_GENERATIONS - 1:
                    population = ga.population_reproduce(scored, NUM_ELITE)

        evolution_wall = time.time() - start_wall
        evolution_steps = self.sim_steps - start_steps
        evolution_trials = self.trial_counter - start_trials
        champion = self.validate_candidates(scored, best_per_generation)
        np.save(BEST_GENOTYPE_FILE, champion["genotype"])
        self._write_evolution_summary(generation + 1, stop_reason, evolution_wall,
                                      evolution_steps, evolution_trials, champion)
        print(f">>> Evolution finished ({stop_reason}). Champion saved to Best.npy: "
              f"{champion['successes']}/{champion['trials']} successful validation trials.", flush=True)

    @staticmethod
    def _maze_columns(summaries, maze):
        trials = [s for s in summaries if s["maze"] == maze]
        return [round(float(np.mean([s["success"] for s in trials])), 3),
                round(float(np.mean([s["fitness"] for s in trials])), 5),
                trials[-1]["outcome"], trials[-1]["steps"]]

    @staticmethod
    def _generation_stats(scored, details, best_index):
        fitness = np.array([f for _, f in scored])

        def rate(maze, key="success"):
            return float(np.mean([s[key] for d in details for s in d if s["maze"] == maze]))

        def best_success(maze):
            return int(all(s["success"] for s in details[best_index] if s["maze"] == maze))

        both = np.mean([all(s["success"] for s in d) for d in details])
        wrong = np.mean([s["wrong_turn"] for d in details for s in d])
        return [round(float(fitness.max()), 5), round(float(fitness.mean()), 5),
                round(float(fitness.std()), 5), round(float(np.median(fitness)), 5),
                round(float(fitness.min()), 5), best_success(fit.MAZE_A), best_success(fit.MAZE_B),
                round(rate(fit.MAZE_A), 3), round(rate(fit.MAZE_B), 3), round(float(both), 3),
                round(float(wrong), 3)]

    def validate_candidates(self, final_scored, best_per_generation):
        """Re-test the strongest genotypes with the evaluation protocol and pick the most reliable."""
        ranked = sorted(final_scored, key=lambda item: item[1], reverse=True)
        candidates = [np.array(g) for g, _ in ranked[:VALIDATION_CANDIDATES]]
        candidates += best_per_generation[-VALIDATION_HISTORY:]
        unique = []
        for genotype in candidates:
            if not any(np.array_equal(genotype, other) for other in unique):
                unique.append(genotype)

        print(f">>> Validating {len(unique)} candidate genotypes "
              f"({VALIDATION_TRIALS_PER_MAZE} trials per maze each)", flush=True)
        results = []
        path = os.path.join(ER_RESULTS_DIR, "champion_validation.csv")
        with open(path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["candidate", "maze", "trial", "outcome", "steps", "fitness", "collision_steps"])
            for index, genotype in enumerate(unique):
                summaries = []
                for repeat in range(VALIDATION_TRIALS_PER_MAZE):
                    for maze in MAZES:
                        seed = EVOLUTION_SEED * 100000 + 99000 + index * 10 + repeat
                        summary = self.run_trial(genotype, maze, seed, training=False)
                        summaries.append(summary)
                        writer.writerow([index, maze, repeat + 1, summary["outcome"], summary["steps"],
                                         summary["fitness"], summary["collision_steps"]])
                successes = sum(s["success"] for s in summaries)
                mean_fitness = float(np.mean([s["fitness"] for s in summaries]))
                results.append({"candidate": index, "genotype": genotype, "successes": successes,
                                "trials": len(summaries), "mean_fitness": mean_fitness})
                print(f"    candidate {index}: {successes}/{len(summaries)} successes, "
                      f"mean fitness {mean_fitness:.3f}", flush=True)
        return max(results, key=lambda r: (r["successes"], r["mean_fitness"]))

    def _write_evolution_summary(self, generations_run, stop_reason, wall, steps, trials, champion):
        summary = {
            "network": {"type": "Elman recurrent network", "inputs": "3 ground darkness + 8 proximity",
                        "hidden": "tanh, recurrent", "outputs": "2 tanh -> wheel speeds",
                        "genome_length": self.genome_length},
            "ga": {"population_size": POPULATION_SIZE, "max_generations": MAX_GENERATIONS,
                   "elite": NUM_ELITE, "tournament_size": ga.TOURNAMENT_SIZE,
                   "crossover_rate_percent": ga.CROSSOVER_RATE, "mutation_rate_percent": ga.MUTATION_RATE,
                   "mutation_std": ga.MUTATION_STD, "gene_range": [ga.GENE_MIN, ga.GENE_MAX],
                   "trials_per_maze_per_generation": TRIALS_PER_MAZE,
                   "early_stop": {"solved_streak_min": SOLVED_STREAK_MIN,
                                  "plateau_generations": PLATEAU_GENERATIONS,
                                  "improvement_eps": IMPROVEMENT_EPS},
                   "validation_trials_per_maze": VALIDATION_TRIALS_PER_MAZE, "seed": EVOLUTION_SEED},
            "fitness_weights": {"stem": fit.STEM_WEIGHT, "correct_arm": fit.ARM_WEIGHT,
                                "success_bonus": fit.SUCCESS_BONUS, "speed_bonus": fit.SPEED_BONUS,
                                "wrong_arm_penalty": fit.WRONG_ARM_PENALTY,
                                "timeout_penalty": fit.TIMEOUT_PENALTY,
                                "collision_penalty": fit.COLLISION_PENALTY},
            "trial": {"time_step_ms": config.TIME_STEP, "max_steps": config.MAX_STEPS,
                      "max_wheel_speed": config.MAX_WHEEL_SPEED, "start_translation": START_TRANSLATION,
                      "start_rotation": START_ROTATION, "mark_translation": MARK_TRANSLATION,
                      "settle_steps": SETTLE_STEPS, "perturbation_enabled": config.PERTURBATION_ENABLED},
            "result": {"generations_run": generations_run, "stop_reason": stop_reason,
                       "evolution_wall_time_s": round(wall, 1), "evolution_sim_steps": steps,
                       "evolution_sim_time_s": round(steps * config.TIME_STEP / 1000.0, 1),
                       "evolution_trials": trials,
                       "champion_validation_successes": champion["successes"],
                       "champion_validation_trials": champion["trials"],
                       "champion_validation_mean_fitness": round(champion["mean_fitness"], 5)},
            "software": {"python": platform.python_version(), "numpy": np.__version__},
        }
        with open(os.path.join(ER_RESULTS_DIR, "evolution_summary.json"), "w") as file:
            json.dump(summary, file, indent=2)

    # ------------------------------------------------------------------ demo and evaluation
    def run_demo(self):
        if not self.wait_for_robot():
            return
        genotype = self.load_best_genotype()
        if genotype is None:
            return
        for maze in MAZES:
            summary = self.run_trial(genotype, maze, config.RANDOM_SEED, training=False)
            print(f"Demo {maze}: {summary['outcome']} after {summary['time_s']} s, "
                  f"{summary['collision_steps']} contact steps", flush=True)

    def run_evaluation(self, lesion=False):
        """Repeated trials of Best.npy in both mazes with the common evaluation protocol."""
        if not self.wait_for_robot():
            return
        genotype = self.load_best_genotype()
        if genotype is None:
            return
        name = "er_lesion" if lesion else "er"
        trace_dir = os.path.join(ER_RESULTS_DIR, "traces")
        os.makedirs(trace_dir, exist_ok=True)
        summary_path = os.path.join(ER_RESULTS_DIR, f"{name}_eval_summary_{noise_tag()}.csv")
        columns = ["controller", "maze", "trial", "seed", "noise", "outcome", "success", "wrong_turn",
                   "steps", "time_s", "collision_steps", "collision_events", "collision_fraction",
                   "path_length_m", "wheel_effort_rad", "mean_compute_us", "final_x", "final_z", "fitness"]
        print(f">>> Evaluating Best.npy ({name}, {noise_tag()}): {EVAL_TRIALS_PER_MAZE} trials per maze",
              flush=True)
        with open(summary_path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for maze_index, maze in enumerate(MAZES):
                for trial in range(1, EVAL_TRIALS_PER_MAZE + 1):
                    seed = config.RANDOM_SEED + 1000 * maze_index + trial
                    summary = self._evaluation_trial(genotype, name, maze, trial, seed, lesion, trace_dir)
                    summary.update({"controller": name, "trial": trial, "noise": noise_tag()})
                    writer.writerow(summary)
                    file.flush()
                    print(f"  {maze} trial {trial}: {summary['outcome']} in {summary['steps']} steps, "
                          f"{summary['collision_events']} contact events", flush=True)
        self._print_evaluation_totals(summary_path)

    def _evaluation_trial(self, genotype, name, maze, trial, seed, lesion, trace_dir):
        logger = EvalLogger(controller_name=name, maze_name=maze, trial_id=trial)
        trace_file, trace = None, None
        if trial <= TRACE_TRIALS:
            trace_path = os.path.join(trace_dir, f"{name}_{maze}_{noise_tag()}_trial{trial}.csv")
            trace_file = open(trace_path, "w", newline="")
            trace = csv.writer(trace_file)
            trace.writerow(["step", "time_s", "x", "z", "gs0", "gs1", "gs2",
                            *[f"ps{i}" for i in range(8)], "v_l", "v_r",
                            *[f"h{i}" for i in range(self.hidden_size)]])
        try:
            return self.run_trial(genotype, maze, seed, training=False, lesion=lesion,
                                  logger=logger, trace=trace)
        finally:
            logger.close()
            if trace_file is not None:
                trace_file.close()

    @staticmethod
    def _print_evaluation_totals(summary_path):
        with open(summary_path, newline="") as file:
            rows = list(csv.DictReader(file))
        for maze in MAZES:
            maze_rows = [r for r in rows if r["maze"] == maze]
            success = sum(int(r["success"]) for r in maze_rows)
            wrong = sum(int(r["wrong_turn"]) for r in maze_rows)
            print(f"  {maze}: success {success}/{len(maze_rows)}, wrong turn {wrong}/{len(maze_rows)}",
                  flush=True)
        print(f">>> Summary written to {os.path.relpath(summary_path, ROOT_DIR)}", flush=True)

    # ------------------------------------------------------------------ fitness display (Lab 4)
    def plot_fitness(self, generation, best_fitness, average_fitness):
        if not self.display:
            return
        width, height = self.display.getWidth(), self.display.getHeight()

        def to_pixel(gen, value):
            value = max(0.0, min(fit.MAX_TRIAL_FITNESS, value))
            return (int(gen * width / max(1, MAX_GENERATIONS - 1)),
                    height - int(value / fit.MAX_TRIAL_FITNESS * (height - 25)))

        if self.prev_plot is not None:
            prev_gen, prev_best, prev_avg = self.prev_plot
            for color, previous, current in ((0xFF0000, prev_best, best_fitness),
                                             (0x00FF00, prev_avg, average_fitness)):
                self.display.setColor(color)
                self.display.drawLine(*to_pixel(prev_gen, previous), *to_pixel(generation, current))
        self.prev_plot = (generation, best_fitness, average_fitness)


MODES = ("evolve", "demo", "evaluate", "lesion")


def run_mode(model, mode):
    if mode == "evolve":
        model.run_evolution()
    elif mode == "demo":
        model.run_demo()
    elif mode == "evaluate":
        model.run_evaluation()
    elif mode == "lesion":
        model.run_evaluation(lesion=True)


def interactive_loop(model):
    keyboard = Keyboard()
    keyboard.enable(model.time_step)
    keys = {"S": "evolve", "R": "demo", "E": "evaluate", "L": "lesion"}
    menu = ("Click the 3D window, then press: (S) evolve a new controller, (R) run Best.npy in both "
            "mazes, (E) evaluate Best.npy, (L) evaluate with the recurrent memory lesioned")
    print(menu, flush=True)
    while True:
        model.step()
        model.read_packets()
        key = keyboard.getKey()
        if key == -1:
            continue
        key &= ~(Keyboard.SHIFT | Keyboard.CONTROL | Keyboard.ALT)
        mode = keys.get(chr(key)) if 0 <= key < 128 else None
        if mode:
            run_mode(model, mode)
            print(menu, flush=True)


def main():
    sys.stdout.reconfigure(line_buffering=True)
    model = SupervisorER()
    batch_mode = os.environ.get("ER_MODE", "").strip().lower()
    try:
        if batch_mode:
            if batch_mode not in MODES:
                print(f"Unknown ER_MODE '{batch_mode}'. Use one of: {', '.join(MODES)}", flush=True)
            else:
                run_mode(model, batch_mode)
            print(">>> ER_MODE run complete.", flush=True)
            model.step()
            model.supervisor.simulationQuit(0)
            model.step()
        else:
            interactive_loop(model)
    except SimulationEnded:
        pass


if __name__ == "__main__":
    main()
