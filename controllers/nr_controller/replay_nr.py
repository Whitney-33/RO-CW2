import csv

from nr_controller import ROOT, MazeNetwork, config


source = ROOT / "results" / "nr_navigation_B_baseline.csv"
output = ROOT / "results" / "nr_navigation_B_baseline_replay.csv"

fields = (
    "dark_input", "cue_voltage_before_reset", "cue_spike", "memory_trace",
    "sides_open", "junction_voltage", "junction_spike",
    "turn_left_spike", "turn_right_spike", "left_trace", "right_trace",
    "left_forward_spikes", "left_reverse_spikes",
    "right_forward_spikes", "right_reverse_spikes", "v_l", "v_r",
)

network = MazeNetwork(config.TIME_STEP / 1000.0)
max_difference = 0.0
count = 0

with (
    source.open(newline="", encoding="utf-8") as recorded_file,
    output.open("w", newline="", encoding="utf-8") as replay_file,
):
    writer = csv.writer(replay_file)
    writer.writerow([
        "step",
        *[f"recorded_{name}" for name in fields],
        *[f"replay_{name}" for name in fields],
    ])

    for row in csv.DictReader(recorded_file):
        ground = [float(row[f"gs{i}"]) for i in range(3)]
        proximity = [float(row[f"ps{i}"]) for i in range(8)]
        _, _, replayed = network.step(ground, proximity)

        recorded = [float(row[name]) for name in fields]
        for original, new in zip(recorded, replayed):
            max_difference = max(max_difference, abs(original - new))

        writer.writerow([row["step"], *recorded, *replayed])
        count += 1

print(f"Replayed {count} steps; max difference = {max_difference:.9g}")
print(f"Saved: {output}")