"""Elman recurrent network and sensor encoding for the evolved (ER) e-puck controller.

This module has no Webots dependency so that it can be unit-tested and reused by
analysis scripts.

Network (one recurrent hidden layer, Elman 1990):

    h(t) = tanh( W_in^T [x(t), 1] + W_rec^T h(t-1) )        hidden state = context
    y(t) = tanh( W_out^T [h(t), 1] )                          y in (-1, 1)^2

    x(t): 3 ground-sensor "darkness" values + 8 proximity values, each in [0, 1]
    y(t): left / right wheel command, later multiplied by config.MAX_WHEEL_SPEED

The hidden state h is the only place where the controller can keep information
over time.  It is set to zero by reset() at the start of every trial.

Genotype: a flat vector of real-valued genes in [-1, 1] (direct encoding, one
gene per connection weight or bias).  Genes are multiplied by WEIGHT_SCALE when
decoded, so that recurrent weights larger than 1 can be represented.

Credits: extends the feed-forward MLP genotype idea of the F20/21RO Lab 4 code
(mlp.py by N. P. Rougier, BSD licence) with a recurrent context layer.
Drafted with the help of a generative AI coding assistant; reviewed and tested
by the group (see controllers/supervisorGA - ER/README.md).
"""

import numpy as np

# ---------------------------------------------------------------------------
# Sensor encoding.  Raw values measured in Webots R2023b in the Lab 4 T-maze
# world (e-puck with E-puckGroundSensors).
# ---------------------------------------------------------------------------
GROUND_WHITE = 840.0    # gs reading on the white floor
GROUND_BLACK = 300.0    # gs reading on the black marker
PROX_BASELINE = 70.0    # ps reading with no wall in range
PROX_CONTACT = 2000.0   # ps reading with the robot body touching a wall

N_GROUND = 3
N_PROXIMITY = 8
N_INPUTS = N_GROUND + N_PROXIMITY
N_HIDDEN = 6
N_OUTPUTS = 2
WEIGHT_SCALE = 4.0


def encode_ground(ground_values):
    """Map raw ground readings to darkness in [0, 1] (0 = white floor, 1 = black marker)."""
    values = np.asarray(ground_values, dtype=float)
    darkness = (GROUND_WHITE - values) / (GROUND_WHITE - GROUND_BLACK)
    return np.clip(darkness, 0.0, 1.0)


def encode_proximity(prox_values):
    """Map raw proximity readings to [0, 1] (0 = nothing in range, 1 = touching a wall)."""
    values = np.asarray(prox_values, dtype=float)
    scaled = (values - PROX_BASELINE) / (PROX_CONTACT - PROX_BASELINE)
    return np.clip(scaled, 0.0, 1.0)


def encode_inputs(ground_values, prox_values):
    """Network input vector: [darkness gs0..gs2, proximity ps0..ps7]."""
    return np.concatenate([encode_ground(ground_values), encode_proximity(prox_values)])


def genome_length(n_inputs=N_INPUTS, n_hidden=N_HIDDEN, n_outputs=N_OUTPUTS):
    """Number of genes: input->hidden (+bias), hidden->hidden, hidden->output (+bias)."""
    return (n_inputs + 1) * n_hidden + n_hidden * n_hidden + (n_hidden + 1) * n_outputs


class ElmanNetwork:
    """Discrete-time recurrent network whose weights are set from a genotype."""

    def __init__(self, n_inputs=N_INPUTS, n_hidden=N_HIDDEN, n_outputs=N_OUTPUTS,
                 weight_scale=WEIGHT_SCALE):
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_outputs = n_outputs
        self.weight_scale = weight_scale
        self.genome_length = genome_length(n_inputs, n_hidden, n_outputs)
        self.w_in = np.zeros((n_inputs + 1, n_hidden))
        self.w_rec = np.zeros((n_hidden, n_hidden))
        self.w_out = np.zeros((n_hidden + 1, n_outputs))
        self.hidden = np.zeros(n_hidden)

    def set_genome(self, genes):
        """Decode a flat gene vector into the three weight matrices."""
        genes = np.asarray(genes, dtype=float)
        if genes.shape != (self.genome_length,):
            raise ValueError(f"expected {self.genome_length} genes, got shape {genes.shape}")
        weights = genes * self.weight_scale
        n_in, n_hid, n_out = self.n_inputs + 1, self.n_hidden, self.n_outputs
        end_in = n_in * n_hid
        end_rec = end_in + n_hid * n_hid
        self.w_in = weights[:end_in].reshape(n_in, n_hid)
        self.w_rec = weights[end_in:end_rec].reshape(n_hid, n_hid)
        self.w_out = weights[end_rec:].reshape(n_hid + 1, n_out)

    def reset(self):
        """Clear the recurrent state (done at the start of every trial)."""
        self.hidden = np.zeros(self.n_hidden)

    def step(self, inputs, use_memory=True):
        """Advance the network by one control step and return the motor outputs.

        use_memory=False is the "memory lesion" used in analysis: the previous
        hidden state is replaced by zeros, turning the network into a purely
        reactive (feed-forward) mapping with the same evolved weights.
        """
        inputs = np.asarray(inputs, dtype=float)
        context = self.hidden if use_memory else np.zeros(self.n_hidden)
        pre_hidden = np.append(inputs, 1.0) @ self.w_in + context @ self.w_rec
        self.hidden = np.tanh(pre_hidden)
        return np.tanh(np.append(self.hidden, 1.0) @ self.w_out)
