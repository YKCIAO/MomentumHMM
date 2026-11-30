from __future__ import annotations
import numpy as np
import warnings

def decode_hmm(model, obs, lengths, save_posterior=True):
    lengths = np.asarray(lengths)
    if lengths.ndim != 1 or np.any(lengths <= 0) or lengths.sum() != len(obs):
        raise ValueError("Invalid sequence lengths.")
    for name in ("startprob_", "transmat_", "emissionprob_"):
        if hasattr(model, name):
            p = getattr(model, name)
            if not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(axis=-1), 1):
                raise ValueError(f"Invalid fitted probabilities: {name}")
    logprob, states = model.decode(obs, lengths=lengths, algorithm="viterbi")
    likelihood = model.score(obs, lengths=lengths)
    history = [float(v) for v in model.monitor_.history]
    delta = history[-1] - history[-2] if len(history) >= 2 else None
    converged = delta is not None and 0 <= delta < model.tol
    if not np.isfinite([logprob, likelihood]).all() or not np.isfinite(history).all():
        raise ValueError("Nonfinite model likelihood.")
    if not converged:
        warnings.warn("EM tolerance convergence not verified; inspect fit diagnostics.")
    result = {"logprob": float(logprob), "state_sequence": states.astype(np.int32),
              "fit_diagnostics": {"viterbi_logprob": float(logprob),
                                  "observation_log_likelihood": float(likelihood),
                                  "em_iterations": int(model.monitor_.iter),
                                  "em_last_delta": delta, "em_tolerance_met": converged,
                                  "em_history_available": history}}
    if save_posterior:
        result["posterior"] = model.predict_proba(obs, lengths=lengths).astype(np.float32)
    return result

def split_sequence_by_lengths(seq, lengths):
    lengths = np.asarray(lengths)
    if lengths.ndim != 1 or np.any(lengths <= 0) or lengths.sum() != len(seq):
        raise ValueError("Invalid decoded sequence lengths.")
    return list(np.split(seq, np.cumsum(lengths)[:-1]))
